from __future__ import annotations

import abc
import contextlib
import copy
import dataclasses
import datetime
import gettext
import json
import logging
import traceback

import numpy
import numpy.typing
import os.path
import pathlib
import shutil
import threading
import time
import typing
import uuid

from nion.data import DataAndMetadata
from nion.swift.model import Changes
from nion.swift.model import DataItem
from nion.swift.model import HDF5Handler
from nion.swift.model import Migration
from nion.swift.model import Model
from nion.swift.model import NDataHandler
from nion.swift.model import Persistence
from nion.swift.model import StorageHandler
from nion.swift.model import Utility
from nion.utils import Event

# the log of data file management: data files created, written, moved and deleted, and how they are opened, closed and
# replaced. its records are at DEBUG, so it is off by default. turn it on with
# logging.getLogger("nion.swift.data_files").setLevel(logging.DEBUG), for example from the console or a debugger. its
# records then go to the app's stderr, not to the Output panel.
data_files_logger = logging.getLogger("nion.swift.data_files")

_ = gettext.gettext

# define the versions that get stored in the JSON files
PROFILE_VERSION = 2
PROJECT_VERSION = 3
PROJECT_VERSION_0_14 = 2


PersistentDictType = typing.Dict[str, typing.Any]
_NDArray = numpy.typing.NDArray[typing.Any]
_CreateStorageHandlerFn = typing.Type[StorageHandler.StorageHandler]


# data above this many bytes is stored in HDF5, and otherwise in ndata.
DEFAULT_LARGE_FORMAT_SIZE = 16 * 1024 * 1024

# a data file whose data nobody holds closes once it has been idle for this many seconds.
DEFAULT_IDLE_FILE_DELAY = 5.0

# a pending HDF5 file is synced once it has had no writes for this many seconds.
DEFAULT_PENDING_FILE_SYNC_DELAY = 2.0

# closing a project tries the refused replaces of HDF5 files by their pending files again for this many seconds in all.
DEFAULT_CLOSE_REPLACE_TIMEOUT = 2.0

# closing a project then tries the refused renames of synced pending files to their ready files again for this many
# seconds in all, since a virus scanner may open a pending file as its last handle closes.
DEFAULT_CLOSE_RENAME_TIMEOUT = 1.0

# a refused replace of an HDF5 file by its pending file is stuck once it has been refused for this many seconds.
DEFAULT_STUCK_REPLACE_DELAY = 60.0


@dataclasses.dataclass(frozen=True)
class ProjectStorageSettings:
    """How a project's file storage chooses where to store data, and how it handles its data files.

    The settings apply to index projects only, not to legacy folder projects or to the project an upgrade writes.
    """

    large_format_size: int = DEFAULT_LARGE_FORMAT_SIZE
    """The number of bytes above which data is stored in HDF5, and otherwise in ndata."""

    idle_file_delay: float = DEFAULT_IDLE_FILE_DELAY
    """The time, by the clock, after which a data file whose data nobody holds closes."""

    pending_file_sync_delay: float = DEFAULT_PENDING_FILE_SYNC_DELAY
    """The time, by the clock, after which a pending HDF5 file with no writes is synced."""

    clock: typing.Callable[[], float] = time.monotonic
    """The clock which times idle files and the syncs of pending files, returning the current time in seconds."""

    hdf5_file_locking: bool = True
    """Whether HDF5 locks the data files it has open, as it does by default."""

    close_replace_timeout: float = DEFAULT_CLOSE_REPLACE_TIMEOUT
    """The time in seconds for which closing the project tries the refused replaces of HDF5 files by their pending files again."""

    close_rename_timeout: float = DEFAULT_CLOSE_RENAME_TIMEOUT
    """The time in seconds for which closing the project then tries the refused renames of pending files to ready files again."""

    close_retry_wait: typing.Callable[[float], None] = time.sleep
    """The function with which closing the project waits between its tries of refused replaces and renames, given the time in seconds."""

    stuck_replace_delay: float = DEFAULT_STUCK_REPLACE_DELAY
    """The time, by the clock, after which a refused replace of an HDF5 file by its pending file is stuck."""


@dataclasses.dataclass(frozen=True)
class StuckDataFileReplacement:
    """A data file whose replace by its pending file has been refused for the stuck replace delay."""

    file_path: pathlib.Path
    """The data file, which keeps the data item's previous data until the replace."""

    data_item_uuid: uuid.UUID | None
    """The uuid of the data item whose file it is, or None if no data item of the project uses the file."""


@dataclasses.dataclass(frozen=True)
class ProjectNameResult:
    """Result of checking a project name is available or of renaming a project.

    project_path is the resulting path that was checked or renamed.
    error_messages will be empty when there are no errors, otherwise it is a sequence of error messages.
    The success property is True when there are no errors and False when there are errors.
    """
    error_messages: typing.Sequence[str]
    project_path: pathlib.Path

    @property
    def success(self) -> bool:
        return not self.error_messages


class ReaderInfo:
    def __init__(self,
                 properties: PersistentDictType,
                 changed_ref: typing.List[bool],
                 storage_handler: StorageHandler.StorageHandler,
                 identifier: str) -> None:
        self.properties = properties
        self.changed_ref = changed_ref
        self.storage_handler = storage_handler
        self.identifier = identifier


class DataItemStorageAdapter:
    """Persistent storage for writing data item properties, relationships, and data to its storage handler."""

    def __init__(self, storage_handler: StorageHandler.StorageHandler, properties: PersistentDictType) -> None:
        self.__storage_handler = storage_handler
        self.__properties = properties

    def close(self) -> None:
        if self.__storage_handler:
            self.__storage_handler.close()
            self.__storage_handler = typing.cast(StorageHandler.StorageHandler, None)

    @property
    def properties(self) -> PersistentDictType:
        return self.__properties

    @property
    def storage_handler(self) -> StorageHandler.StorageHandler:
        return self.__storage_handler

    def rewrite_item(self, item: Persistence.PersistentObject) -> None:
        file_datetime = getattr(item, "created_local")
        self.__storage_handler.write_properties(Migration.transform_from_latest(copy.deepcopy(self.__properties)), file_datetime)

    def update_data(self, item: Persistence.PersistentObject, data: StorageHandler.StoredData | None, data_descriptor: DataAndMetadata.DataDescriptor | None) -> None:
        file_datetime = getattr(item, "created_local")
        if data is not None and data_descriptor:
            self.__storage_handler.write_data(data, data_descriptor, file_datetime)

    def reserve_data(self, item: Persistence.PersistentObject, data_shape: typing.Tuple[int, ...], data_dtype: numpy.typing.DTypeLike, data_descriptor: DataAndMetadata.DataDescriptor) -> None:
        file_datetime = getattr(item, "created_local")
        self.__storage_handler.reserve_data(data_shape, data_dtype, data_descriptor, file_datetime)

    def load_data(self, item: Persistence.PersistentObject) -> StorageHandler.StoredData | None:
        return self.__storage_handler.read_data()


class MigrationReader(typing.Protocol):

    def _get_migration_stages(self) -> typing.Sequence[ProjectStorageSystemMigrationStage]: ...

    def _find_data_items(self, migration_stage: ProjectStorageSystemMigrationStage) -> typing.Sequence[StorageHandler.StorageHandler]: ...

    def _read_library_properties(self, migration_stage: ProjectStorageSystemMigrationStage) -> PersistentDictType: ...


class MigrationWriter(typing.Protocol):

    def _migrate_data_item(self, reader_info: ReaderInfo, index: int, count: int) -> typing.Optional[ReaderInfo]: ...

    def _migrate_library_properties(self, library_properties: PersistentDictType, reader_info_list: typing.List[ReaderInfo]) -> None: ...


def migrate_to_latest(source_project_storage_system: MigrationReader,
                      target_project_storage_system: MigrationWriter) -> None:
    """Migrate the library data in source to target, upgrading them in the process.

    If target is None, then migration is done in place.
    """
    library_properties = None
    data_item_uuids = set()
    reader_info_list = list()
    library_updates: typing.Dict[uuid.UUID, typing.Dict[str, typing.Any]] = dict()
    deletions = list()

    # iterate through migration stages from newest to oldest, reading data items, updating them to the latest
    # version, and copying them to the new library. migration stages are the high level directories representing
    # different library versions up to 13. after version 13, files are stored in project files which have their own
    # versioning. run newest to oldest so that deletions in newer libraries won't be migrated; nor will data items
    # in older projects with the same uuid in a newer project.

    source_library_uuid: uuid.UUID | None = None

    for migration_stage in source_project_storage_system._get_migration_stages():

        # find all data items for the given migration stage and return a list of storage handlers.
        # examples of storage handlers are NDataHandler and HDF5Handler. these give low level access to the file.
        # every storage handler must be closed.
        storage_handlers = source_project_storage_system._find_data_items(migration_stage)

        # next, construct a list of ReaderInfo objects. ReaderInfo stores the properties portion of the data item,
        # whether it has been changed during migration, whether it is a large format file, its storage handler,
        # and an identifier key. this loop skips files that cannot be read but prints an error message.
        preliminary_reader_info_list: typing.List[ReaderInfo] = list()
        for storage_handler in storage_handlers:
            try:
                storage_handler_properties = storage_handler.read_properties()
                assert storage_handler_properties is not None
                properties = Migration.transform_to_latest(storage_handler_properties)
                reader_info = ReaderInfo(properties, [False], storage_handler, storage_handler.reference)
                preliminary_reader_info_list.append(reader_info)
            except Exception:
                storage_handler.close()
                logging.debug("Error reading %s", storage_handler.reference)
                import traceback
                traceback.print_exc()
                traceback.print_stack()
            storage_handler.prepare_move()

        new_library_properties = source_project_storage_system._read_library_properties(migration_stage)

        # grab the source_library_uuid if not known already
        if not source_library_uuid:
            source_library_uuid = uuid.UUID(new_library_properties.get("uuid", str(uuid.uuid4())))

        # now read the library properties which contains the data item deletions. data item deletions exist to
        # facilitate switching between library versions. if the user deletes an item in a newer library, that item
        # is marked as deleted so that if migration is performed again, that deleted item will not be re-migrated.
        for deletion in copy.deepcopy(new_library_properties.get("data_item_deletions", list())):
            if deletion not in deletions:
                deletions.append(deletion)

        # set library properties to one from the first/newest migration stage encountered with library properties.
        if library_properties is None:
            library_properties = copy.deepcopy(new_library_properties)

        # next, for each item in the list of ReaderInfo objects, migrate it to the latest version. doing this may
        # produce additional library updates in preliminary_library_updates. these are changes to the library that
        # must be made in order to move information that at one point was stored in the data item files into the
        # library. an example is a computation, which was originally stored in the data item file itself.
        preliminary_library_updates: typing.Dict[uuid.UUID, PersistentDictType] = dict()
        Migration.migrate_to_latest(preliminary_reader_info_list, preliminary_library_updates)

        # finally, for each item in the preliminary_reader_info_list, confirm that it is the latest version and then
        # check whether it has a unique UUID that hasn't been deleted, and, if so, try to copy the data item to its
        # new location. if successful, mark the data item as having been added to the new library and add any
        # preliminary library updates to the library updates list to be applied later.
        count = len(preliminary_reader_info_list)
        for index, reader_info in enumerate(preliminary_reader_info_list):
            properties = reader_info.properties
            try:
                version = properties.get("version", 0)
                if version == DataItem.DataItem.writer_version:
                    data_item_uuid = uuid.UUID(properties["uuid"])
                    if data_item_uuid not in data_item_uuids:
                        if not str(data_item_uuid) in deletions:
                            new_reader_info = target_project_storage_system._migrate_data_item(reader_info, index, count)
                            if new_reader_info:
                                reader_info_list.append(new_reader_info)
                                data_item_uuids.add(data_item_uuid)
                                library_update = preliminary_library_updates.get(data_item_uuid)
                                if library_update:
                                    library_updates[data_item_uuid] = library_update
            except Exception:
                logging.debug(f"Error reading {reader_info.storage_handler.reference}")
                import traceback
                traceback.print_exc()
                traceback.print_stack()

        for storage_handler in storage_handlers:
            storage_handler.close()

    assert len(reader_info_list) == len(data_item_uuids)

    assert library_properties is not None

    # for each data item represented by a ReaderInfo object, apply its library updates. this will include
    # connections, computations, and display items. for instance, before version 13, the data item and display item
    # were both stored in the data item file; this migrates the display portion to the library properties.
    for reader_info in reader_info_list:
        properties = reader_info.properties
        properties = Utility.clean_dict(copy.deepcopy(properties) if properties else dict())
        version = properties.get("version", 0)
        if version == DataItem.DataItem.writer_version:
            data_item_uuid = uuid.UUID(typing.cast(str, properties.get("uuid", str(uuid.uuid4()))))
            library_update = library_updates.get(data_item_uuid, dict())
            assert library_update is not None
            library_properties.setdefault("connections", list()).extend(library_update.get("connections", list()))
            library_properties.setdefault("computations", list()).extend(library_update.get("computations", list()))
            library_properties.setdefault("display_items", list()).extend(library_update.get("display_items", list()))

    connections_list = library_properties.get("connections", list())
    assert len(connections_list) == len({connection.get("uuid") for connection in connections_list})

    computations_list = library_properties.get("computations", list())
    assert len(computations_list) == len({computation.get("uuid") for computation in computations_list})

    # migrate the library properties
    Migration.migrate_library_to_latest(library_properties)

    # TODO: add consistency checks: no duplicated items [by uuid] such as connections or computations or data items

    assert library_properties["version"] == PROJECT_VERSION

    # propagate the UUID
    if source_library_uuid is not None:
        library_properties["uuid"] = str(source_library_uuid)

    target_project_storage_system._migrate_library_properties(library_properties, reader_info_list)


class PersistentStorageSystem(Persistence.PersistentStorageInterface):
    """Abstract base class for persistent storage which implements the persistent storage interface.

    Subclasses must implement _read_untransformed_properties and _write_untransformed_properties to read/write to persistent storage.

    The `load_properties` method must be called after instantiating the subclass.
    """

    def __init__(self) -> None:
        super().__init__()
        self.__identifier = str(uuid.uuid4())  # only used when subclasses do not override
        self.__properties: PersistentDictType = dict()
        self.__properties_lock = threading.RLock()
        self.__write_delay_counts: typing.Dict[Persistence.PersistentObject, int] = dict()
        self.__write_delay_count = 0

    def close(self) -> None:
        pass

    def reset(self) -> None:
        pass

    def get_identifier(self) -> str:
        return self.__identifier

    @abc.abstractmethod
    def _read_untransformed_properties(self) -> PersistentDictType:
        """Read internal properties from persistent storage.

        Always returns a new copy.
        """
        ...

    @abc.abstractmethod
    def _write_untransformed_properties(self, untransformed_properties: PersistentDictType) -> None:
        """Write internal properties, retrieved using _get_properties, to persistent storage."""
        ...

    def __set_persistent_storage(self, item: Persistence.PersistentObject, persistent_dict: typing.Optional[Persistence.PersistentDictType], persistent_storage: typing.Optional[Persistence.PersistentStorageInterface]) -> None:
        with self.__properties_lock:
            persistent_storage = typing.cast(typing.Optional[PersistentStorageSystem], persistent_storage)
            if persistent_storage:
                persistent_storage._unregister_persistent_dict(item)
            item.persistent_storage = persistent_storage
            if persistent_storage:
                persistent_storage._register_persistent_dict(item, persistent_dict)
            for key in item.item_names:
                component_item = item.get_item(key)
                if component_item:
                    d = item.persistent_storage._get_item_persistent_dict(item, key) if item.persistent_storage else None
                    self.__set_persistent_storage(component_item, d if persistent_dict is not None else None, item.persistent_storage if persistent_dict is not None else None)
            for key in item.relationship_names:
                for index, relationship_item in enumerate(item.get_relationship_items(key)):
                    d = item.persistent_storage._get_relationship_persistent_dict(item, relationship_item, key, index) if item.persistent_storage else None
                    self.__set_persistent_storage(relationship_item, d if persistent_dict is not None else None, item.persistent_storage if persistent_dict is not None else None)

    def set_root_item(self, item: Persistence.PersistentObject) -> None:
        """Set the storage system for this item."""
        self.__set_persistent_storage(item, self.__properties, self)

    def unload_item(self, item: Persistence.PersistentObject) -> None:
        self._unregister_persistent_dict(item)

    def load_properties(self) -> None:
        """Read properties and store them in internal storage. Should be called immediately after instantiation."""
        with self.__properties_lock:
            self.__properties = self._transform_properties(self._read_untransformed_properties())

    def get_properties(self) -> PersistentDictType:
        with self.__properties_lock:
            return copy.deepcopy(self.__properties)

    def get_combined_properties(self) -> typing.Tuple[PersistentDictType, typing.Sequence[Persistence.ReaderError]]:
        # dummy implementation for now until this is combined with load_properties.
        # subclass may override.
        with self.__properties_lock:
            return self.get_properties(), list()

    @property
    def storage_uuid(self) -> uuid.UUID | None:
        try:
            with self.__properties_lock:
                return uuid.UUID(self.__properties.get("uuid", str(uuid.uuid4()))) if self.__properties else None
        except Exception as e:
            return None

    @property
    def is_storage_empty(self) -> bool:
        with self.__properties_lock:
            return self.__properties is not None and not self.__properties

    @property
    def storage_version(self) -> int | None:
        try:
            with self.__properties_lock:
                return self.__properties.get("version", None) if self.__properties else None
        except Exception as e:
            return None

    def migrate_to_latest(self) -> None:
        pass

    def _register_persistent_dict(self, item: Persistence.PersistentObject, persistent_dict: typing.Optional[PersistentDictType]) -> None:
        setattr(item, "__persistent_dict", persistent_dict)

    def _unregister_persistent_dict(self, item: Persistence.PersistentObject) -> None:
        setattr(item, "__persistent_dict", None)

    def _get_persistent_dict(self, item: Persistence.PersistentObject) -> typing.Optional[PersistentDictType]:
        return getattr(item, "__persistent_dict", None)

    def _get_item_persistent_dict(self, container: Persistence.PersistentObject, key: str) -> typing.Optional[PersistentDictType]:
        d = getattr(container, "__persistent_dict", None)
        return d[key] if d is not None else None

    def _get_relationship_persistent_dict(self, container: Persistence.PersistentObject, item: Persistence.PersistentObject, key: str, index: int) -> typing.Optional[PersistentDictType]:
        d = getattr(container, "__persistent_dict", None)
        return d[key][index] if d is not None else None

    def _get_relationship_persistent_dict_by_uuid(self, container: Persistence.PersistentObject, item: Persistence.PersistentObject, key: str) -> typing.Optional[PersistentDictType]:
        d = getattr(container, "__persistent_dict", None)
        if d is not None:
            item_uuid = str(item.uuid)
            for item_d in d.get(key, list()):
                if item_d.get("uuid") == item_uuid:  # a little dangerous, comparing the uuid str's, significantly faster
                    return typing.cast(PersistentDictType, item_d)
        return None

    def __write_properties_if_not_delayed(self, item: typing.Optional[Persistence.PersistentObject]) -> None:
        if not item or self.__write_delay_counts.get(item, 0) == 0:
            self._write_item_properties(item)

    def _write_item_properties(self, item: typing.Optional[Persistence.PersistentObject]) -> None:
        persistent_object_parent = item.persistent_object_parent if item else None
        # if it's the root and not write delayed, write it out.
        if not persistent_object_parent:
            if self.__write_delay_count == 0:
                with self.__properties_lock:
                    self._write_untransformed_properties(self._untransform_properties(self.__properties))
        else:
            self.__write_properties_if_not_delayed(persistent_object_parent.parent)

    def _transform_properties(self, properties: PersistentDictType) -> PersistentDictType:
        # subclasses can override to implement transformations to the properties before writing to disk, often for backwards compatibility.
        return properties

    def _untransform_properties(self, properties: PersistentDictType) -> PersistentDictType:
        # subclasses can override to implement un-transformations to the properties before writing to disk, often for backwards compatibility.
        return properties

    def get_item_properties(self, item: Persistence.PersistentObject) -> PersistentDictType | None:
        return self._get_persistent_dict(item)

    def __update_modified_and_get_storage_dict(self, item: Persistence.PersistentObject) -> PersistentDictType:
        # update modified time on object and all parent objects in internal storage
        storage_dict = self._get_persistent_dict(item)
        assert storage_dict is not None
        with self.__properties_lock:
            storage_dict["modified"] = item.modified.isoformat()
        persistent_object_parent = item.persistent_object_parent
        parent = persistent_object_parent.parent if persistent_object_parent else None
        if parent:
            self.__update_modified_and_get_storage_dict(parent)
        return storage_dict

    def insert_relationship_item(self, parent: Persistence.PersistentObject, name: str, before_index: int, item: Persistence.PersistentObject) -> None:
        # insert item in internal storage
        self.__set_persistent_storage(item, item.write_to_dict(), self)
        self._insert_item(parent, name, before_index, item)

    def remove_relationship_item(self, parent: Persistence.PersistentObject, name: str, index: int, item: Persistence.PersistentObject) -> None:
        self._remove_item(parent, name, index, item)
        self.__set_persistent_storage(item, None, None)

    def load_relationship_item(self, parent: Persistence.PersistentObject, name: str, before_index: int, item: Persistence.PersistentObject) -> None:
        d = self._get_relationship_persistent_dict_by_uuid(parent, item, name) or dict()
        self.__set_persistent_storage(item, d, self)

    def unload_relationship_item(self, parent: Persistence.PersistentObject, item: Persistence.PersistentObject) -> None:
        self.__set_persistent_storage(item, None, None)

    def load_component_item(self, parent: Persistence.PersistentObject, name: str, item: Persistence.PersistentObject) -> None:
        d = self._get_item_persistent_dict(parent, name) or dict()
        self.__set_persistent_storage(item, d, self)

    def _insert_item(self, parent: Persistence.PersistentObject, name: str, before_index: int, item: Persistence.PersistentObject) -> None:
        storage_dict = self.__update_modified_and_get_storage_dict(parent)
        with self.__properties_lock:
            item_list = storage_dict.setdefault(name, list())
            item_list.insert(before_index, self._get_persistent_dict(item))
        self.__write_properties_if_not_delayed(parent)

    def _remove_item(self, parent: Persistence.PersistentObject, name: str, index: int, item: Persistence.PersistentObject) -> None:
        # remove item from internal storage
        storage_dict = self.__update_modified_and_get_storage_dict(parent)
        with self.__properties_lock:
            item_list = storage_dict[name]
            del item_list[index]
        self.__write_properties_if_not_delayed(parent)

    def set_component_item(self, parent: Persistence.PersistentObject, name: str, item: typing.Optional[Persistence.PersistentObject]) -> None:
        storage_dict = self.__update_modified_and_get_storage_dict(parent)
        if item:
            # set the item and update its persistent context
            with self.__properties_lock:
                self.__set_persistent_storage(item, item.write_to_dict(), self)
                storage_dict[name] = self._get_persistent_dict(item)
        else:
            # clear the item
            with self.__properties_lock:
                storage_dict.pop(name, None)
                if item:
                    self.__set_persistent_storage(item, None, None)
        self.__write_properties_if_not_delayed(parent)

    def set_property(self, object: Persistence.PersistentObject, name: str, value: typing.Any, delayed: bool = False) -> None:
        # set property in internal storage. if the delayed flag is set, it will not trigger a write to disk.
        storage_dict = self.__update_modified_and_get_storage_dict(object)
        with self.__properties_lock:
            storage_dict[name] = value
        if not delayed:
            self.__write_properties_if_not_delayed(object)

    def clear_property(self, object: Persistence.PersistentObject, name: str) -> None:
        # clear property in internal storage
        storage_dict = self.__update_modified_and_get_storage_dict(object)
        with self.__properties_lock:
            storage_dict.pop(name, None)
        self.__write_properties_if_not_delayed(object)

    def get_storage_property(self, item: Persistence.PersistentObject, name: str) -> typing.Optional[str]:
        return None

    def read_external_data(self, item: Persistence.PersistentObject, name: str) -> typing.Any:
        return None

    def write_external_data(self, item: Persistence.PersistentObject, name: str, value: StorageHandler.StoredData) -> None:
        pass

    def reserve_external_data(self, item: Persistence.PersistentObject, name: str, data_shape: typing.Tuple[int, ...], data_dtype: numpy.typing.DTypeLike, data_descriptor: tuple[bool, int, int]) -> None:
        pass

    def enter_write_delay(self, object: Persistence.PersistentObject) -> None:
        count = self.__write_delay_counts.setdefault(object, 0)
        self.__write_delay_counts[object] = count + 1

    def exit_write_delay(self, object: Persistence.PersistentObject) -> None:
        count = self.__write_delay_counts.get(object, 1)
        count -= 1
        if count == 0:
            self.__write_delay_counts.pop(object)
        else:
            self.__write_delay_counts[object] = count

    def is_write_delayed(self, item: Persistence.PersistentObject) -> bool:
        return self.__write_delay_counts.get(item, 0) > 0

    def rewrite_item(self, item: Persistence.PersistentObject) -> None:
        self.__write_properties_if_not_delayed(item)

    def check_restore_item(self, data_item_uuid: uuid.UUID) -> None:
        """Raise Changes.UndeleteRefusedError if restore_item would be refused."""

    def restore_item(self, data_item_uuid: uuid.UUID) -> typing.Optional[PersistentDictType]:
        raise NotImplementedError()

    def prune(self) -> None:
        pass

    def enter_transaction(self) -> None:
        self.__write_delay_count += 1

    def exit_transaction(self) -> None:
        self.__write_delay_count -= 1
        if self.__write_delay_count == 0:
            self.__write_properties_if_not_delayed(None)

    def _get_persistence_write_count(self, item: Persistence.PersistentObject) -> typing.Optional[int]:
        return None


class FilePersistentStorageSystem(PersistentStorageSystem):
    """File based persistent storage system."""

    def __init__(self, path: pathlib.Path) -> None:
        self.__path = path
        super().__init__()

    def close(self) -> None:
        pass

    @property
    def path(self) -> pathlib.Path:
        return self.__path

    def _read_untransformed_properties(self) -> PersistentDictType:
        properties = dict()
        if self.__path and self.__path.exists():
            try:
                with self.__path.open("r") as fp:
                    properties = json.load(fp)
            except Exception:
                os.replace(self.__path, self.__path.with_suffix(".bak"))
        return properties

    def _write_untransformed_properties(self, untransformed_properties: PersistentDictType) -> None:
        if self.__path:
            with Utility.AtomicFileWriter(self.__path) as fp:
                properties = Utility.clean_dict(untransformed_properties)
                json.dump(properties, fp)


class MemoryPersistentStorageSystem(PersistentStorageSystem):
    """File based persistent storage system. Useful for testing."""

    def __init__(self, *, library_properties: typing.Optional[PersistentDictType] = None) -> None:
        self.__library_untransformed_properties = library_properties if library_properties is not None else dict()
        super().__init__()

    def close(self) -> None:
        pass

    def _read_untransformed_properties(self) -> PersistentDictType:
        return copy.deepcopy(self.__library_untransformed_properties)

    def _write_untransformed_properties(self, untransformed_properties: PersistentDictType) -> None:
        self.__library_untransformed_properties.clear()
        self.__library_untransformed_properties.update(untransformed_properties)

    def set_library_properties(self, library_properties: PersistentDictType) -> None:
        self.__library_untransformed_properties.clear()
        self.__library_untransformed_properties.update(library_properties)
        self.load_properties()


class ProjectStorageSystemMigrationStage:
    pass


def make_storage_handler_attributes(data_item: DataItem.DataItem, n_bytes_override: int | None = None) -> StorageHandler.StorageHandlerAttributes:
    dimensional_shape = data_item.dimensional_shape
    data_dtype = data_item.data_dtype
    n_bytes = n_bytes_override if n_bytes_override is not None else typing.cast(int, numpy.prod(dimensional_shape, dtype=numpy.int64)) * numpy.dtype(data_dtype).itemsize
    return StorageHandler.StorageHandlerAttributes(data_item.uuid, data_item.created_local, data_item.session_id, n_bytes)


def _get_modified_datetime(properties: PersistentDictType) -> datetime.datetime:
    # the modified time in the properties as a naive utc datetime. a missing or unparseable value counts as earliest.
    try:
        modified = datetime.datetime.fromisoformat(properties["modified"])
    except (KeyError, TypeError, ValueError):
        return datetime.datetime.min
    if modified.tzinfo is not None:
        modified = modified.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return modified


class ProjectStorageSystem(PersistentStorageSystem):
    """Persistent storage system to provide special handling of data items."""

    def __init__(self) -> None:
        super().__init__()
        self.__storage_adapter_map: typing.Dict[uuid.UUID, DataItemStorageAdapter] = dict()

    def close(self) -> None:
        for storage_adapter in self.__storage_adapter_map.values():
            storage_adapter.close()
        self.__storage_adapter_map.clear()

    def close_released_files(self) -> None:
        """Close the data files which nobody holds or has used for a while, and do the moves, deletes and replacements waiting for them. Main thread only."""
        pass

    def get_data_item_uuids_holding_pending_files(self) -> typing.Sequence[uuid.UUID]:
        """Return the uuids of the data items whose pending file waits only for the data item to let go of its loaded data.

        Main thread only.
        """
        return list()

    def complete_pending_file(self, data_item_uuid: uuid.UUID) -> bool:
        """Replace the data item's file with its pending file if it can; return whether it did.

        Main thread only. The caller may hold the data item's lock.
        """
        return False

    def is_data_file_replacement_pending(self, file_path: pathlib.Path) -> bool:
        """Return whether the data file at file_path still waits for its replace by a pending file. Main thread only."""
        return False

    def take_stuck_data_file_replacements(self) -> typing.Sequence[StuckDataFileReplacement]:
        """Return the data file replacements which became stuck since the last call. Main thread only."""
        return list()

    @abc.abstractmethod
    def _get_storage_handler_factory(self, storage_handler_attributes: StorageHandler.StorageHandlerAttributes) -> StorageHandler.StorageHandlerFactoryLike: ...

    @abc.abstractmethod
    def _make_storage_handler(self, storage_handler_attributes: StorageHandler.StorageHandlerAttributes, file_handler: typing.Optional[StorageHandler.StorageHandlerFactoryLike] = None) -> StorageHandler.StorageHandler: ...

    @abc.abstractmethod
    def _find_storage_handlers(self) -> typing.Sequence[StorageHandler.StorageHandler]: ...

    @abc.abstractmethod
    def _remove_storage_handler(self, storage_handler: StorageHandler.StorageHandler, *, safe: bool = False) -> None: ...

    @abc.abstractmethod
    def _replace_storage_handler(self, storage_handler: StorageHandler.StorageHandler, storage_handler_attributes: StorageHandler.StorageHandlerAttributes) -> StorageHandler.StorageHandler: ...

    @abc.abstractmethod
    def _restore_item(self, data_item_uuid: uuid.UUID) -> typing.Optional[PersistentDictType]: ...

    @abc.abstractmethod
    def _prune(self) -> None: ...

    @abc.abstractmethod
    def _is_storage_handler_named_for_data_item(self, storage_handler: StorageHandler.StorageHandler, data_item_uuid: uuid.UUID) -> bool: ...

    @abc.abstractmethod
    def _delete_duplicate_storage_handler(self, storage_handler: StorageHandler.StorageHandler, data_item_uuid: uuid.UUID) -> None: ...

    @abc.abstractmethod
    def _discard_removed_storage_handler(self, storage_handler: StorageHandler.StorageHandler) -> None: ...

    def _take_restored_storage_handler(self, data_item_uuid: uuid.UUID) -> StorageHandler.StorageHandler | None:
        # the storage handler for a data item restored where its file is, if it was; otherwise None.
        return None

    # for migration

    @abc.abstractmethod
    def _get_migration_stages(self) -> typing.Sequence[ProjectStorageSystemMigrationStage]: ...

    @abc.abstractmethod
    def _find_data_items(self, migration_stage: ProjectStorageSystemMigrationStage) -> typing.Sequence[StorageHandler.StorageHandler]: ...

    @abc.abstractmethod
    def _migrate_data_item(self, reader_info: ReaderInfo, index: int, count: int) -> typing.Optional[ReaderInfo]: ...

    @abc.abstractmethod
    def _migrate_library_properties(self, library_properties: PersistentDictType, reader_info_list: typing.List[ReaderInfo]) -> None: ...

    @abc.abstractmethod
    def _read_library_properties(self, migration_stage: ProjectStorageSystemMigrationStage) -> PersistentDictType: ...

    @abc.abstractmethod
    def normalize_project_data_path(self) -> None: ...

    def rename_project(self, name: str) -> ProjectNameResult:
        """Rename the project.

        Returns a ProjectNameResult.
        ProjectNameResult.project_path will be the new project path or the original if the project path did not change.
        ProjectNameResult.error_messages will be empty when there are no errors, otherwise it will contain any error messages.
        The project path changing names does not indicate success, only the ProjectNameResult.success should be used to check success.
        """
        raise NotImplementedError("rename_project not implemented")

    @property
    def _data_properties_map(self) -> typing.Dict[uuid.UUID, DataItemStorageAdapter]:
        return self.__storage_adapter_map

    def reset(self) -> None:
        self.__storage_adapter_map = dict()

    def _get_persistence_write_count(self, item: Persistence.PersistentObject) -> typing.Optional[int]:
        return getattr(self._data_properties_map[item.uuid].storage_handler, "_write_count", None)

    def _get_relationship_persistent_dict(self, container: Persistence.PersistentObject, item: Persistence.PersistentObject, key: str, index: int) -> typing.Optional[PersistentDictType]:
        if key == "data_items":
            return self._data_properties_map[item.uuid].properties
        else:
            return super()._get_relationship_persistent_dict(container, item, key, index)

    def _get_relationship_persistent_dict_by_uuid(self, container: Persistence.PersistentObject, item: Persistence.PersistentObject, key: str) -> typing.Optional[PersistentDictType]:
        if key == "data_items":
            return self._data_properties_map[item.uuid].properties
        else:
            return super()._get_relationship_persistent_dict_by_uuid(container, item, key)

    def register_storage_handler(self, storage_handler: StorageHandler.StorageHandler, properties: PersistentDictType) -> None:
        data_item_uuid = uuid.UUID(properties["uuid"])
        assert data_item_uuid not in self.__storage_adapter_map
        storage_adapter = DataItemStorageAdapter(storage_handler, properties)
        self.__storage_adapter_map[data_item_uuid] = storage_adapter

    def get_combined_properties(self) -> typing.Tuple[PersistentDictType, typing.Sequence[Persistence.ReaderError]]:
        """Read data items from the data reference handler and return as a dict.

        The dict may contain keys for data_items, display_items, data_structures, connections, and computations.
        """
        storage_handlers = self._find_storage_handlers()

        reader_info_list = list()
        reader_error_list = list()
        # the data item uuid of each file read, parsed with the rest of the file so that a malformed uuid is an error for
        # that file.
        data_item_uuids: dict[ReaderInfo, uuid.UUID] = dict()
        for storage_handler in storage_handlers:
            try:
                storage_handler_properties = storage_handler.read_properties()
                storage_handler.prepare_move()
                assert storage_handler_properties is not None
                # a file marked removed belongs to a removed data item. it is skipped, as earlier versions skip it, and
                # discarded.
                if storage_handler_properties.get("version") == HDF5Handler.REMOVED_FILE_VERSION:
                    storage_handler.close()
                    self._discard_removed_storage_handler(storage_handler)
                    continue
                combined_properties = Migration.transform_to_latest(storage_handler_properties)
                assert combined_properties.get("uuid")
                data_item_uuid = uuid.UUID(combined_properties["uuid"])
                reader_info = ReaderInfo(combined_properties, [False], storage_handler, storage_handler.reference)
                reader_info_list.append(reader_info)
                data_item_uuids[reader_info] = data_item_uuid
            except Exception as e:
                # a file which cannot be read is closed and left in place.
                storage_handler.close()
                reader_error_list.append(Persistence.ReaderError(storage_handler.reference, e, traceback.extract_stack()))

        # a data item with more than one file of the version this reads takes its properties and its data from one of
        # them; the others are closed and deleted. a file written by another version is never chosen over one of this
        # version, and never deleted. a file marked removed is not one of these: it is deleted by the code above.
        reader_infos_by_uuid: dict[uuid.UUID, list[ReaderInfo]] = dict()
        for reader_info in reader_info_list:
            if reader_info.properties.get("version", 0) == DataItem.DataItem.writer_version:
                reader_infos_by_uuid.setdefault(data_item_uuids[reader_info], list()).append(reader_info)
        chosen_reader_infos = set[ReaderInfo]()
        for data_item_uuid, data_item_reader_infos in reader_infos_by_uuid.items():
            chosen_reader_info = self.__choose_reader_info(data_item_uuid, data_item_reader_infos)
            chosen_reader_infos.add(chosen_reader_info)
            for reader_info in data_item_reader_infos:
                if reader_info is not chosen_reader_info:
                    logging.getLogger("loader").warning(f"Data item {data_item_uuid} has another data file {reader_info.identifier}; using {chosen_reader_info.identifier}.")
                    reader_info.storage_handler.close()
                    self._delete_duplicate_storage_handler(reader_info.storage_handler, data_item_uuid)
        # a file of another version stays associated with its data item, as before, unless the data item has a file of
        # this version. then it is closed and left in place.
        for reader_info in reader_info_list:
            if reader_info.properties.get("version", 0) != DataItem.DataItem.writer_version and data_item_uuids[reader_info] in reader_infos_by_uuid:
                reader_info.storage_handler.close()
        reader_info_list = [reader_info for reader_info in reader_info_list if reader_info in chosen_reader_infos or data_item_uuids[reader_info] not in reader_infos_by_uuid]

        # to allow later writing back to storage, associate the data items with their storage adapters
        for reader_info in reader_info_list:
            storage_handler = reader_info.storage_handler
            combined_properties = reader_info.properties
            data_item_uuid = data_item_uuids[reader_info]
            storage_adapter = DataItemStorageAdapter(storage_handler, combined_properties)
            old_storage_adapter = self.__storage_adapter_map.pop(data_item_uuid, None)
            if old_storage_adapter:
                old_storage_adapter.close()
            self.__storage_adapter_map[data_item_uuid] = storage_adapter

        combined_properties = self.get_properties()

        # ensure unique connections
        connections_list = combined_properties.get("connections", list())
        assert len(connections_list) == len({connection.get("uuid") for connection in connections_list})

        # ensure unique computations
        computations_list = combined_properties.get("computations", list())
        assert len(computations_list) == len({computation.get("uuid") for computation in computations_list})

        # note: combined properties are already "transformed" so there is currently no transform capability for data items.

        for reader_info in reader_info_list:
            data_item_properties = reader_info.properties if reader_info.properties else dict()
            if data_item_properties.get("version", 0) == DataItem.DataItem.writer_version:
                combined_properties.setdefault("data_items", list()).append(data_item_properties)

        def data_item_created(data_item_properties: PersistentDictType) -> str:
            # created is a utc timestamp
            earliest_datetime = datetime.datetime.fromtimestamp(0, tz=datetime.timezone.utc).isoformat()
            return typing.cast(str, data_item_properties.get("created", earliest_datetime))

        data_items_copy = sorted(combined_properties.get("data_items", list()), key=data_item_created)
        if len(data_items_copy) > 0:
            combined_properties["data_items"] = data_items_copy

        return combined_properties, reader_error_list

    def __choose_reader_info(self, data_item_uuid: uuid.UUID, reader_infos: typing.Sequence[ReaderInfo]) -> ReaderInfo:
        # choose the file with the newest modified time. on a tie, prefer the file named for the data item, then the
        # lexically first path.
        reader_infos_by_path = sorted(reader_infos, key=lambda reader_info: reader_info.identifier)
        return max(reader_infos_by_path, key=lambda reader_info: (_get_modified_datetime(reader_info.properties), self._is_storage_handler_named_for_data_item(reader_info.storage_handler, data_item_uuid)))

    # override
    def _write_item_properties(self, item: typing.Optional[Persistence.PersistentObject]) -> None:
        if item and isinstance(item, DataItem.DataItem):
            self.__rewrite_data_item_properties(item)
        else:
            super()._write_item_properties(item)

    def _transform_properties(self, properties: PersistentDictType) -> PersistentDictType:
        # called by the base class to transform properties after reading from storage. this is where we can apply any transformations needed for the data item properties.
        return Model.transform_forward(copy.deepcopy(properties))

    def _untransform_properties(self, properties: PersistentDictType) -> PersistentDictType:
        # called by the base class to untransform properties before writing to storage. this is where we can apply any transformations needed for the data item properties.
        # clean_dict returns a new json-clean copy, which transform_backward is free to modify without modifying the live properties.
        return Model.transform_backward(Utility.clean_dict(properties))

    # override
    def _insert_item(self, parent: Persistence.PersistentObject, name: str, before_index: int, item: Persistence.PersistentObject) -> None:
        if isinstance(item, DataItem.DataItem):
            item_uuid = item.uuid
            storage_handler = self._take_restored_storage_handler(item_uuid)
            if storage_handler is None:
                storage_handler = self._make_storage_handler(make_storage_handler_attributes(item))
            assert item_uuid not in self.__storage_adapter_map
            persistent_dict = self._get_persistent_dict(item)
            assert persistent_dict is not None
            storage_adapter = DataItemStorageAdapter(storage_handler, persistent_dict)
            self.__storage_adapter_map[item_uuid] = storage_adapter
        else:
            super()._insert_item(parent, name, before_index, item)

    # override
    def _remove_item(self, parent: Persistence.PersistentObject, name: str, index: int, item: Persistence.PersistentObject) -> None:
        if isinstance(item, DataItem.DataItem):
            assert item.uuid in self.__storage_adapter_map
            storage = self.__storage_adapter_map.get(item.uuid)
            assert storage
            data_files_logger.debug("data item removed: %s, data item %s", storage.storage_handler.reference, item.uuid)
            self._remove_storage_handler(storage.storage_handler, safe=True)
            self.__storage_adapter_map.pop(item.uuid).close()
        else:
            super()._remove_item(parent, name, index, item)

    # override
    def get_storage_property(self, item: Persistence.PersistentObject, name: str) -> typing.Optional[str]:
        if isinstance(item, DataItem.DataItem):
            return self.__get_data_item_property(item, name)
        return super().get_storage_property(item, name)

    # override
    def read_external_data(self, item: Persistence.PersistentObject, name: str) -> typing.Any:
        if isinstance(item, DataItem.DataItem) and name == "data":
            return self.__read_data_item_data(item)
        return super().read_external_data(item, name)

    # override
    def write_external_data(self, item: Persistence.PersistentObject, name: str, value: StorageHandler.StoredData) -> None:
        if isinstance(item, DataItem.DataItem) and name == "data":
            self.__write_data_item_data(item, value)
        else:
            super().write_external_data(item, name, value)

    # override
    def reserve_external_data(self, item: Persistence.PersistentObject, name: str, data_shape: typing.Tuple[int, ...], data_dtype: numpy.typing.DTypeLike, data_descriptor: tuple[bool, int, int]) -> None:
        if isinstance(item, DataItem.DataItem) and name == "data":
            self.__reserve_data_item_data(item, data_shape, numpy.dtype(data_dtype), DataAndMetadata.DataDescriptor(data_descriptor[0], data_descriptor[1], data_descriptor[2]))
        else:
            super().reserve_external_data(item, name, data_shape, data_dtype, data_descriptor)

    # override
    def rewrite_item(self, item: Persistence.PersistentObject) -> None:
        if isinstance(item, DataItem.DataItem):
            self.__rewrite_data_item_properties(item)
        else:
            super().rewrite_item(item)

    def restore_item(self, data_item_uuid: uuid.UUID) -> typing.Optional[PersistentDictType]:
        return self.__restore_item(data_item_uuid)

    def prune(self) -> None:
        self._prune()

    def find_data_items(self) -> typing.Sequence[StorageHandler.StorageHandler]:
        return self._find_storage_handlers()

    def migrate_to_latest(self) -> None:
        migrate_to_latest(self, self)

    def __get_data_item_properties(self, data_item: DataItem.DataItem) -> PersistentDictType:
        storage_adapter = self.__storage_adapter_map.get(data_item.uuid)
        assert storage_adapter
        return storage_adapter.properties

    def __get_data_item_property(self, data_item: DataItem.DataItem, name: str) -> typing.Optional[str]:
        if name == "file_path":
            storage = self.__storage_adapter_map.get(data_item.uuid)
            return storage.storage_handler.reference if storage else None
        return None

    def __read_data_item_data(self, data_item: DataItem.DataItem) -> StorageHandler.StoredData | None:
        storage_adapter = self.__storage_adapter_map.get(data_item.uuid)
        assert storage_adapter
        return storage_adapter.load_data(data_item)

    def __ensure_valid_storage_adapter(self, data_item: DataItem.DataItem, n_bytes: int, force_large_format: bool) -> DataItemStorageAdapter:
        # check to see if the existing storage adapter is still suitable for the data item with the new size n_bytes
        # if not, create a new storage adapter and replace the old one.
        storage_adapter = self.__storage_adapter_map.get(data_item.uuid)
        assert storage_adapter
        storage_handler = storage_adapter.storage_handler
        storage_handler_attributes = make_storage_handler_attributes(data_item, n_bytes)
        storage_handler_type = self._get_storage_handler_factory(storage_handler_attributes).get_storage_handler_type()
        if storage_handler_type != storage_handler.storage_handler_type:
            properties = storage_adapter.properties
            new_storage_handler = self._replace_storage_handler(storage_handler, storage_handler_attributes)
            data_files_logger.debug("data file storage type changed: %s, data item %s, previous file %s", new_storage_handler.reference, data_item.uuid, storage_handler.reference)
            storage_handler.close()
            new_storage_adapter = DataItemStorageAdapter(new_storage_handler, properties)
            self.__storage_adapter_map[data_item.uuid] = new_storage_adapter
            new_storage_adapter.rewrite_item(data_item)
            return new_storage_adapter
        return storage_adapter

    def __write_data_item_data(self, data_item: DataItem.DataItem, data: StorageHandler.StoredData | None) -> None:
        if not self.is_write_delayed(data_item):
            n_bytes = typing.cast(int, numpy.prod(data.shape, dtype=numpy.int64)) * numpy.dtype(data.dtype).itemsize if data is not None else 0
            storage_adapter = self.__ensure_valid_storage_adapter(data_item, n_bytes, False)
            storage_adapter.update_data(data_item, data, data_item.data_descriptor)

    def __reserve_data_item_data(self, data_item: DataItem.DataItem, data_shape: typing.Tuple[int, ...], data_dtype: numpy.typing.DTypeLike, data_descriptor: DataAndMetadata.DataDescriptor) -> None:
        n_bytes = typing.cast(int, numpy.prod(data_shape, dtype=numpy.int64)) * numpy.dtype(data_dtype).itemsize
        storage_adapter = self.__ensure_valid_storage_adapter(data_item, n_bytes, False)
        storage_adapter.reserve_data(data_item, data_shape, data_dtype, data_descriptor)

    def __rewrite_data_item_properties(self, data_item: DataItem.DataItem) -> None:
        if not self.is_write_delayed(data_item):
            storage_adapter = self.__storage_adapter_map.get(data_item.uuid)
            assert storage_adapter
            storage_adapter.rewrite_item(data_item)

    def __restore_item(self, data_item_uuid: uuid.UUID) -> typing.Optional[PersistentDictType]:
        return self._restore_item(data_item_uuid)


class FileProjectStorageSystemMigrationStage(ProjectStorageSystemMigrationStage):
    def __init__(self, library_path: pathlib.Path, library_folder: pathlib.Path) -> None:
        self.library_path = library_path
        self.library_folder = library_folder



class FileProjectStorageSystem(ProjectStorageSystem):

    _file_handler_factories: typing.List[StorageHandler.StorageHandlerFactoryLike] = [NDataHandler.NDataHandlerFactory(), HDF5Handler.HDF5HandlerFactory()]

    def __init__(self, project_path: pathlib.Path, project_data_path: pathlib.Path | None = None, *,
                 large_format_size: int = DEFAULT_LARGE_FORMAT_SIZE, idle_file_delay: float = DEFAULT_IDLE_FILE_DELAY,
                 pending_file_sync_delay: float = DEFAULT_PENDING_FILE_SYNC_DELAY, clock: typing.Callable[[], float] | None = None,
                 hdf5_file_locking: bool = True, close_replace_timeout: float = DEFAULT_CLOSE_REPLACE_TIMEOUT,
                 close_rename_timeout: float = DEFAULT_CLOSE_RENAME_TIMEOUT, close_retry_wait: typing.Callable[[float], None] = time.sleep,
                 stuck_replace_delay: float = DEFAULT_STUCK_REPLACE_DELAY) -> None:
        """Make the storage system of the project at project_path.

        Data above large_format_size bytes is stored in HDF5. A data file whose data nobody holds closes once it has
        been idle for idle_file_delay seconds, and a pending HDF5 file is synced once it has had no writes for
        pending_file_sync_delay seconds. The clock returns the current time in seconds, and defaults to time.monotonic.
        HDF5 locks the files it has open unless hdf5_file_locking is False. Closing the project tries the refused
        replaces of HDF5 files by their pending files again for close_replace_timeout seconds, and then the refused
        renames of pending files to ready files for close_rename_timeout seconds, waiting between tries with
        close_retry_wait. A replace which the file system refuses for stuck_replace_delay seconds is stuck.
        """
        super().__init__()
        self.__project_path = project_path
        self.__project_data_path = project_data_path
        self.__large_format_size = large_format_size
        # HDF5 files given up while in use, and files waiting to be renamed or deleted, until nothing has them open.
        self.__hdf5_deferred_files = HDF5Handler.HDF5DeferredFiles(sync_delay=pending_file_sync_delay, clock=clock or time.monotonic, close_replace_timeout=close_replace_timeout,
                                                                  close_rename_timeout=close_rename_timeout, close_retry_wait=close_retry_wait, file_locking=hdf5_file_locking,
                                                                  stuck_replace_delay=stuck_replace_delay)
        # current HDF5 files whose data nobody holds close here once idle.
        self.__hdf5_idle_files = HDF5Handler.HDF5IdleFiles(delay=idle_file_delay, clock=clock or time.monotonic)
        self.__hdf5_handler_factory = HDF5Handler.HDF5HandlerFactory(self.__hdf5_deferred_files, self.__hdf5_idle_files, file_locking=hdf5_file_locking)
        self._file_handler_factories = [NDataHandler.NDataHandlerFactory(), self.__hdf5_handler_factory]
        # the files of data items restored where they are, by data item uuid, until the data items are inserted: the
        # canonical file, and the pending file which replaces it, if any. main thread only.
        self.__restored_file_paths: dict[uuid.UUID, tuple[pathlib.Path, pathlib.Path | None, str | None]] = dict()

    def close(self) -> None:
        super().close()
        self.__hdf5_deferred_files.close()
        self.__hdf5_idle_files.close()

    def close_released_files(self) -> None:
        is_changed = self.__hdf5_deferred_files.close_released_files()
        is_changed = self.__hdf5_idle_files.close_idle_files() or is_changed
        # a pass which changed anything records what is left: the HDF5 files open in this process, and those of this
        # storage system which are idle, retired and pending.
        if is_changed and data_files_logger.isEnabledFor(logging.DEBUG):
            data_files_logger.debug("released files closed: %s, file type HDF5, open files %s, idle files %s, retired files %s, pending files %s", self.__project_data_path,
                                    HDF5Handler.HDF5FileEntry.get_open_count(), self.__hdf5_idle_files.idle_count, self.__hdf5_deferred_files.retired_count,
                                    self.__hdf5_deferred_files.pending_count)

    def get_data_item_uuids_holding_pending_files(self) -> typing.Sequence[uuid.UUID]:
        handlers = set(self.__hdf5_deferred_files.get_handlers_waiting_for_data_handle())
        if not handlers:
            return list()
        return [data_item_uuid for data_item_uuid, storage_adapter in self._data_properties_map.items() if storage_adapter.storage_handler in handlers]

    def complete_pending_file(self, data_item_uuid: uuid.UUID) -> bool:
        storage_adapter = self._data_properties_map.get(data_item_uuid)
        storage_handler = storage_adapter.storage_handler if storage_adapter else None
        return isinstance(storage_handler, HDF5Handler.HDF5Handler) and storage_handler.complete_pending_file_unless_busy()

    def is_data_file_replacement_pending(self, file_path: pathlib.Path) -> bool:
        return self.__hdf5_deferred_files.is_canonical_file_pending(file_path)

    def take_stuck_data_file_replacements(self) -> typing.Sequence[StuckDataFileReplacement]:
        if not (stuck_replacements := self.__hdf5_deferred_files.take_stuck_replacements()):
            return list()
        data_item_uuids = {pathlib.Path(storage_adapter.storage_handler.reference): data_item_uuid for data_item_uuid, storage_adapter in self._data_properties_map.items()}
        return [StuckDataFileReplacement(canonical_file_path, data_item_uuids.get(canonical_file_path)) for _, canonical_file_path in stuck_replacements]

    def _wait_for_file_syncs(self) -> None:
        # wait until the HDF5 file syncs requested so far have run. for testing.
        self.__hdf5_deferred_files._wait_for_syncs()

    def normalize_project_data_path(self) -> None:
        # in order to be resilient to name changes, first make a list of folders in project_data_folders which
        # (1) can be constructed and (2) which exist. if none actually exist, see if one exists based on the
        # root name. then, if a folder exists, use it. otherwise, use the first one that can be constructed from
        # either the project_data_folders or the root name. this method is expected to supply a project_data_path
        # that can be written; the case where the project is created is where the folder will not exist in the
        # first place.
        project_data_folder_paths = list()
        existing_project_data_folder_paths = list()
        # always prefer the index file root with " Data" suffix first
        project_data_folder_path = self.__project_path.with_name(self.__project_path.stem + " Data")
        if not project_data_folder_path.is_absolute():
            project_data_folder_path = self.__project_path.parent / project_data_folder_path
        project_data_folder_paths.append(project_data_folder_path)
        if project_data_folder_path.exists():
            existing_project_data_folder_paths.append(project_data_folder_path)
        # now check for any folders listed in the properties
        properties, errors = self.get_combined_properties()
        for project_data_folder in properties.get("project_data_folders", list()):
            project_data_folder_path = pathlib.Path(project_data_folder)
            if not project_data_folder_path.is_absolute():
                project_data_folder_path = self.__project_path.parent / project_data_folder_path
            project_data_folder_paths.append(project_data_folder_path)
            if project_data_folder_path.exists():
                existing_project_data_folder_paths.append(project_data_folder_path)
        if existing_project_data_folder_paths:
            self.__project_data_path = existing_project_data_folder_paths[0]
        else:
            self.__project_data_path = project_data_folder_paths[0] if len(project_data_folder_paths) > 0 else self.__project_data_path

    @property
    def project_path(self) -> pathlib.Path:
        return self.__project_path

    def _read_untransformed_properties(self) -> PersistentDictType:
        properties = dict()
        if self.__project_path and self.__project_path.exists():
            with self.__project_path.open("r") as fp:
                properties = json.load(fp)
        return properties

    def _write_untransformed_properties(self, untransformed_properties: PersistentDictType) -> None:
        self.__write_properties_inner(untransformed_properties)

    def __write_properties_inner(self, properties: PersistentDictType) -> None:
        # properties must be json-clean and may be modified.
        if self.__project_path:
            # atomically overwrite
            with Utility.AtomicFileWriter(self.__project_path) as fp:
                project_data_paths = list()
                for project_data_path in [self.__project_data_path] if self.__project_data_path else []:
                    if project_data_path.parent == self.__project_path.parent:
                        project_data_path = project_data_path.relative_to(project_data_path.parent)
                    project_data_paths.append(project_data_path)
                project_uuid = uuid.uuid4()
                properties.setdefault("uuid", str(project_uuid))
                properties.setdefault("version", PROJECT_VERSION)
                properties["project_data_folders"] = [str(project_data_path) for project_data_path in project_data_paths]
                # json.dumps uses the C encoder, whereas json.dump always uses the much slower pure Python encoder.
                fp.write(json.dumps(properties))

    def get_identifier(self) -> str:
        return str(self.__project_path)

    def _get_storage_handler_factory(self, storage_handler_attributes: StorageHandler.StorageHandlerAttributes) -> StorageHandler.StorageHandlerFactoryLike:
        # if there are two handlers, first is small, second is large
        # if there is only one handler, it is used in all cases
        is_large_format = storage_handler_attributes.n_bytes > self.__large_format_size
        return self._file_handler_factories[-1] if is_large_format else self._file_handler_factories[0]

    def _make_storage_handler(self, storage_handler_attributes: StorageHandler.StorageHandlerAttributes, file_handler_factory: typing.Optional[StorageHandler.StorageHandlerFactoryLike] = None) -> StorageHandler.StorageHandler:
        file_handler_factory = file_handler_factory if file_handler_factory else self._get_storage_handler_factory(storage_handler_attributes)
        assert self.__project_data_path is not None
        return file_handler_factory.make(self.__project_data_path / self.__get_base_path(storage_handler_attributes))

    def _find_storage_handlers(self) -> typing.Sequence[StorageHandler.StorageHandler]:
        return self.__find_storage_handlers(self.__project_data_path, is_load=True)

    def _remove_storage_handler(self, storage_handler: StorageHandler.StorageHandler, *, safe: bool = False) -> None:
        assert self.__project_data_path is not None
        file_path = pathlib.Path(storage_handler.reference)
        trash_file_path = self.__project_data_path / "trash" / file_path.name
        # a removal which can be undone moves the file into the trash. an HDF5 file whose data is held stays open at its
        # path for its holders instead, marked removed, and moves into the trash after the last holder lets go.
        if safe and isinstance(storage_handler, HDF5Handler.HDF5Handler) and storage_handler.release_for_removal(trash_file_path):
            return
        storage_handler.prepare_move()  # moving files in the storage handler requires it to be closed.
        if safe and file_path.exists():
            try:
                HDF5Handler.move_data_file_to_trash(file_path, trash_file_path, reason="data item removed")
            except OSError as e:
                # an HDF5 file whose move is refused moves at a later pass, as a held one does.
                if isinstance(storage_handler, HDF5Handler.HDF5Handler):
                    data_files_logger.debug("removed data file move refused, to be tried again: %s, error %s", file_path, e)
                    storage_handler.retire_removed_file(trash_file_path)
                    return
                raise
        storage_handler.remove()

    def _replace_storage_handler(self, storage_handler: StorageHandler.StorageHandler, storage_handler_attributes: StorageHandler.StorageHandlerAttributes) -> StorageHandler.StorageHandler:
        new_storage_handler = self._make_storage_handler(storage_handler_attributes)
        self._remove_storage_handler(storage_handler)
        return new_storage_handler

    def _restore_item(self, data_item_uuid: uuid.UUID) -> typing.Optional[PersistentDictType]:
        assert self.__project_data_path is not None
        # a removed file which has not yet moved into the trash is restored where it is: its marker is removed, and it
        # becomes the data item's file again when the data item is inserted, while its earlier holders keep reading it.
        # a removed pending file becomes the pending file of the data item's canonical file again; the canonical file,
        # if it is still there, holds the previous data, and is kept and unmarked until the pending file replaces it.
        if (removed_file := self.__hdf5_deferred_files.restore_removed_file(data_item_uuid)) is not None:
            try:
                storage_handler_properties = self.__unmark_removed_file(removed_file.file_path)
                if removed_file.canonical_file_path is not None:
                    self.__keep_removed_canonical_file(removed_file.canonical_file_path)
            except Changes.UndeleteRefusedError:
                # the removal stands, and a later undo tries again.
                self.__hdf5_deferred_files.add_removed_file(removed_file)
                raise
            if removed_file.canonical_file_path is not None:
                self.__restored_file_paths[data_item_uuid] = (removed_file.canonical_file_path, removed_file.file_path, removed_file.canonical_modified)
            else:
                self.__restored_file_paths[data_item_uuid] = (removed_file.file_path, None, None)
            return Migration.transform_to_latest(storage_handler_properties)
        trash_dir = self.__project_data_path / "trash"
        # a data file in the trash is normally named for its data item, so only that file is read. files named
        # otherwise are found by reading every file in the trash.
        named_file_paths = {str(file_path) for file_path in trash_dir.glob(self.__get_data_file_stem(data_item_uuid) + ".*")} if trash_dir.exists() else set()
        if (properties := self.__restore_item_from_storage_handlers(self.__make_storage_handlers(named_file_paths), data_item_uuid)) is not None:
            return properties
        return self.__restore_item_from_storage_handlers(self.__find_storage_handlers(trash_dir, skip_trash=False), data_item_uuid)

    def check_restore_item(self, data_item_uuid: uuid.UUID) -> None:
        # the restore writes the removed file, and the canonical file of a removed pending file, whether or not the pending
        # file has moved into the trash, unless the canonical file's mark was refused. it also opens the data item's HDF5
        # file in the trash for writing and moves it back. each file is renamed before it is opened, since Windows refuses
        # a rename while another program has the file open, and h5py raises a plain OSError for such a file there, as it
        # does for a damaged one.
        assert self.__project_data_path is not None
        data_file_stem = self.__get_data_file_stem(data_item_uuid)
        canonical_file_name = data_file_stem + ".h5"
        trash_dir = self.__project_data_path / "trash"
        # each of the data item's files in the trash is renamed to a hidden name and back, which another program refuses as
        # it would refuse the move. a crash between the renames leaves the hidden file in the trash, which the next load
        # deletes with the rest of the trash, as earlier versions do too. a hidden file which refused the rename back is
        # named back first.
        for file_handler_factory in self._file_handler_factories:
            file_path = trash_dir / (data_file_stem + file_handler_factory.get_extension())
            hidden_file_path = file_path.with_name("." + file_path.name)
            if hidden_file_path.exists() and not file_path.exists():
                self.__rename_restore_file(hidden_file_path, file_path, file_path)
            if file_path.exists():
                self.__rename_restore_file(file_path, hidden_file_path, file_path)
                self.__rename_restore_file(hidden_file_path, file_path, file_path)
        # each file at its path is renamed to its own name, which changes nothing on disk. a file which this process has
        # open isn't renamed, since Windows refuses that rename for this process's own handle too, which the restore's
        # writes share.
        file_paths = list(self.__hdf5_deferred_files.get_restore_file_paths(data_item_uuid, canonical_file_name))
        for file_path in file_paths:
            if not HDF5Handler.HDF5FileEntry.is_path_open(file_path):
                self.__rename_restore_file(file_path, file_path, file_path)
        if (trash_file_path := trash_dir / canonical_file_name).exists():
            file_paths.append(trash_file_path)
        # on macOS and Linux a lock doesn't refuse a rename, and h5py raises BlockingIOError for an HDF5 file lock which
        # another program holds.
        for file_path in file_paths:
            try:
                self.__hdf5_handler_factory.check_file_writable(file_path)
            except (PermissionError, BlockingIOError) as e:
                raise Changes.UndeleteRefusedError(file_path) from e

    # rename a file which the restore needs, or raise UndeleteRefusedError with the file's visible path, which a file
    # browser shows.
    def __rename_restore_file(self, file_path: pathlib.Path, new_file_path: pathlib.Path, visible_file_path: pathlib.Path) -> None:
        try:
            os.rename(file_path, new_file_path)
        except PermissionError as e:
            raise Changes.UndeleteRefusedError(visible_file_path) from e

    def __unmark_removed_file(self, file_path: pathlib.Path) -> PersistentDictType:
        # set the version in the properties of the HDF5 file back to the one this version writes; return the properties.
        try:
            with contextlib.closing(self.__hdf5_handler_factory.make(file_path)) as storage_handler:
                storage_handler_properties = storage_handler.read_properties()
                storage_handler_properties["version"] = DataItem.DataItem.writer_version
                storage_handler.write_properties(storage_handler_properties, datetime.datetime.now())
        except (PermissionError, BlockingIOError) as e:
            raise Changes.UndeleteRefusedError(file_path) from e
        return storage_handler_properties

    def __keep_removed_canonical_file(self, file_path: pathlib.Path) -> None:
        # keep the canonical file of a restored pending file, which is marked removed or waits to be deleted. it holds
        # the previous data, consistent with its properties, until the pending file replaces it.
        was_waiting_to_delete = self.__hdf5_deferred_files.keep_file(file_path)
        if self.__hdf5_deferred_files.forget_unmarked_file(file_path) or not file_path.exists():
            return
        try:
            self.__unmark_removed_file(file_path)
        except Changes.UndeleteRefusedError:
            if was_waiting_to_delete:
                self.__hdf5_deferred_files.delete_file(file_path)
            raise

    def __restore_item_from_storage_handlers(self, storage_handlers: typing.Sequence[StorageHandler.StorageHandler], data_item_uuid: uuid.UUID) -> typing.Optional[PersistentDictType]:
        # restore the data item from whichever storage handler holds it and close the storage handlers.
        # return the data item properties, or None if none of the storage handlers holds it.
        assert self.__project_data_path is not None
        data_item_uuid_str = str(data_item_uuid)
        try:
            for storage_handler in storage_handlers:
                storage_handler_properties = storage_handler.read_properties()
                assert storage_handler_properties is not None
                # a file which moved into the trash after its holders let go is marked removed. remove the marker before
                # the data item reads the file.
                if storage_handler_properties.get("uuid", None) == data_item_uuid_str and storage_handler_properties.get("version") == HDF5Handler.REMOVED_FILE_VERSION:
                    storage_handler_properties["version"] = DataItem.DataItem.writer_version
                    storage_handler.write_properties(storage_handler_properties, datetime.datetime.now())
                properties = Migration.transform_to_latest(storage_handler_properties)
                if properties.get("uuid", None) == data_item_uuid_str:
                    data_item = DataItem.DataItem(item_uuid=data_item_uuid)
                    with contextlib.closing(data_item):
                        data_item.begin_reading()
                        data_item.read_from_dict(properties)
                        data_item.finish_reading()
                        old_file_path = storage_handler.reference
                        new_file_path = storage_handler.factory.make_path(self.__project_data_path / self.__get_base_path(make_storage_handler_attributes(data_item)))
                        if not os.path.exists(new_file_path):
                            os.makedirs(os.path.dirname(new_file_path), exist_ok=True)
                            storage_handler.prepare_move()  # moving files in the storage handler requires it to be closed.
                            HDF5Handler.move_data_file(pathlib.Path(old_file_path), pathlib.Path(new_file_path), reason=f"data item {data_item_uuid} restored")
                        elif self.__hdf5_deferred_files.is_deleted_file(pathlib.Path(new_file_path)):
                            # the data item's earlier file is still there, open for its holders, waiting to be deleted.
                            # the file from the trash becomes a pending file which replaces it once it is closed. the
                            # earlier file is kept first, so that a refusal leaves the file from the trash where it is.
                            self.__keep_removed_canonical_file(pathlib.Path(new_file_path))
                            pending_file_path, _ = HDF5Handler.find_pending_file_path(pathlib.Path(new_file_path), 1)
                            storage_handler.prepare_move()  # moving files in the storage handler requires it to be closed.
                            HDF5Handler.move_data_file(pathlib.Path(old_file_path), pending_file_path, reason=f"data item {data_item_uuid} restored")
                            canonical_properties = self.__hdf5_handler_factory.read_file_properties(pathlib.Path(new_file_path))
                            canonical_modified = HDF5Handler.get_stored_modified_json(canonical_properties) if canonical_properties is not None else None
                            self.__restored_file_paths[data_item_uuid] = (pathlib.Path(new_file_path), pending_file_path, canonical_modified)
                        return properties
        finally:
            for storage_handler in storage_handlers:
                storage_handler.close()
        return None

    def _prune(self) -> None:
        if self.__project_data_path:
            trash_dir = self.__project_data_path / "trash"
            for file_path in trash_dir.rglob("*"):
                # the date is not a reliable way of determining the age since a user may trash an old file. for now,
                # we just delete anything in the trash at startup. future version may have an index file for
                # tracking items in the trash. when items are again retained in the trash, update the disabled
                # test_delete_and_undelete_from_file_storage_system_restores_data_item_after_reload
                file_path.unlink()
                data_files_logger.debug("trash file deleted at load: %s", file_path)

    def _is_storage_handler_named_for_data_item(self, storage_handler: StorageHandler.StorageHandler, data_item_uuid: uuid.UUID) -> bool:
        return pathlib.Path(storage_handler.reference).stem == self.__get_data_file_stem(data_item_uuid)

    def _delete_duplicate_storage_handler(self, storage_handler: StorageHandler.StorageHandler, data_item_uuid: uuid.UUID) -> None:
        # delete the closed file. a file which cannot be deleted stays in place; the next load chooses the same file over
        # it again.
        file_path = pathlib.Path(storage_handler.reference)
        try:
            HDF5Handler.move_data_file(file_path, None, reason=f"another file of data item {data_item_uuid} chosen, at load")
        except FileNotFoundError:
            # a file which vanished since the scan is already gone, as the delete intends.
            data_files_logger.debug("data file already gone: %s, reason another file of data item %s chosen, at load", file_path, data_item_uuid)
        except OSError as e:
            logging.getLogger("loader").warning(f"Unable to delete data file {file_path} ({e}).")
            data_files_logger.debug("duplicate data file delete at load refused: %s, data item %s, error %s", file_path, data_item_uuid, e)

    def _discard_removed_storage_handler(self, storage_handler: StorageHandler.StorageHandler) -> None:
        # delete the closed file. a file which cannot be deleted stays in place, and the next load skips it again.
        try:
            HDF5Handler.move_data_file(pathlib.Path(storage_handler.reference), None, reason="marked removed, at load")
        except OSError as e:
            logging.getLogger("loader").warning(f"Unable to delete removed data file {storage_handler.reference} ({e}).")

    def _take_restored_storage_handler(self, data_item_uuid: uuid.UUID) -> StorageHandler.StorageHandler | None:
        if (restored_file_paths := self.__restored_file_paths.pop(data_item_uuid, None)) is not None:
            file_path, pending_file_path, canonical_modified = restored_file_paths
            if pending_file_path is not None:
                return self.__hdf5_handler_factory.make_pending(file_path, pending_file_path, canonical_modified)
            return self.__hdf5_handler_factory.make(file_path)
        return None

    @property
    def _trash_dir(self) -> pathlib.Path:
        assert self.__project_data_path is not None
        return self.__project_data_path / "trash"

    def _migrate_data_item(self, reader_info: ReaderInfo, index: int, count: int) -> typing.Optional[ReaderInfo]:
        storage_handler = reader_info.storage_handler
        properties = reader_info.properties
        properties = Utility.clean_dict(copy.deepcopy(properties) if properties else dict())
        data_item_uuid = uuid.UUID(typing.cast(str, properties["uuid"]))
        old_data_item = DataItem.DataItem(item_uuid=data_item_uuid)
        with contextlib.closing(old_data_item):
            old_data_item.begin_reading()
            old_data_item.read_from_dict(properties)
            old_data_item.finish_reading()
            old_data_item_path = storage_handler.reference
            # ask the storage system for the file handler for the data item path
            file_handler_factory = self.__get_file_handler_factory_for_file(str(old_data_item_path))
            # ask the storage system to make a storage handler (an instance of a file handler) for the data item
            # this ensures that the storage handler (file format) is the same as before.
            with contextlib.closing(self._make_storage_handler(make_storage_handler_attributes(old_data_item), file_handler_factory)) as target_storage_handler:
                if target_storage_handler and storage_handler.reference != target_storage_handler.reference:
                    os.makedirs(os.path.dirname(target_storage_handler.reference), exist_ok=True)
                    target_storage_handler.prepare_move()
                    shutil.copyfile(storage_handler.reference, target_storage_handler.reference)
                    shutil.copystat(storage_handler.reference, target_storage_handler.reference)
                    target_storage_handler.write_properties(Migration.transform_from_latest(copy.deepcopy(properties)), datetime.datetime.now())
                    logging.getLogger("migration").info(f"Copying data item ({index + 1}/{count}) {data_item_uuid} to new library.")
                    return ReaderInfo(properties, [False], target_storage_handler, target_storage_handler.reference)
            logging.getLogger("migration").warning(f"Unable to copy data item {data_item_uuid} to new library.")
            return None

    def _migrate_library_properties(self, library_properties: PersistentDictType, reader_info_list: typing.List[ReaderInfo]) -> None:
        self.__write_properties_inner(Utility.clean_dict(library_properties))
        for reader_info in reader_info_list:
            data_item_properties = Utility.clean_dict(reader_info.properties if reader_info.properties else dict())
            if data_item_properties.get("version", 0) == DataItem.DataItem.writer_version:
                # file modified dates are stored as local timestamps
                earliest_datetime = datetime.datetime.fromtimestamp(0).isoformat()
                created = typing.cast(str, data_item_properties.get("created", earliest_datetime))
                file_datetime = DataItem.DatetimeToStringConverter().convert_back(created) or datetime.datetime.now()
                # storage handler has already been closed; writing properties MAY reopen it.
                # close it by "prepare for move".
                # this should be redesigned so that storage handler lifetime is well defined.
                # TODO: storage handler open/close is bad design.
                reader_info.storage_handler.write_properties(reader_info.properties, file_datetime)
                reader_info.storage_handler.prepare_move()

    @staticmethod
    def _get_migration_paths(library_path: pathlib.Path) -> typing.List[typing.Tuple[pathlib.Path, pathlib.Path]]:
        return [
            (library_path / "Nion Swift Library 13.nslib", library_path / "Nion Swift Data 13"),
            (library_path / "Nion Swift Library 12.nslib", library_path / "Nion Swift Data 12"),
            (library_path / "Nion Swift Workspace.nslib", library_path / "Nion Swift Data 11"),
            (library_path / "Nion Swift Workspace.nslib", library_path / "Nion Swift Data 10"),
            (library_path / "Nion Swift Workspace.nslib", library_path / "Nion Swift Data"),
        ]

    def _get_migration_stages(self) -> typing.Sequence[ProjectStorageSystemMigrationStage]:
        return list([FileProjectStorageSystemMigrationStage(p, f) for p, f in self._get_migration_paths(self.__project_path.parent)])

    def _read_library_properties(self, migration_stage: ProjectStorageSystemMigrationStage) -> PersistentDictType:
        migration_stage = typing.cast(FileProjectStorageSystemMigrationStage, migration_stage)
        properties = dict()
        project_path = migration_stage.library_path
        if project_path and os.path.exists(project_path):
            try:
                with project_path.open("r") as fp:
                    properties = json.load(fp)
            except Exception:
                os.replace(project_path, project_path.with_suffix(".bak"))
        return properties

    def _find_data_items(self, migration_stage: ProjectStorageSystemMigrationStage) -> typing.Sequence[StorageHandler.StorageHandler]:
        migration_stage = typing.cast(FileProjectStorageSystemMigrationStage, migration_stage)
        return self.__find_storage_handlers(migration_stage.library_folder)

    @staticmethod
    def __get_data_file_stem(data_item_uuid: uuid.UUID) -> str:
        # data_item_uuid.bytes.encode('base64').rstrip('=\n').replace('/', '_')
        # and back: data_item_uuid = uuid.UUID(bytes=(slug + '==').replace('_', '/').decode('base64'))
        # also:

        def encode(uuid_: uuid.UUID, alphabet: str) -> str:
            result = str()
            uuid_int = uuid_.int
            while uuid_int:
                uuid_int, digit = divmod(uuid_int, len(alphabet))
                result += alphabet[digit]
            return result

        return "data_" + encode(data_item_uuid, "ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890")  # 25 character results

    def __get_base_path(self, storage_handler_attributes: StorageHandler.StorageHandlerAttributes) -> pathlib.Path:
        created_local = storage_handler_attributes.created_local
        session_id = storage_handler_attributes.session_id
        path_components = created_local.strftime("%Y-%m-%d").split('-')
        session_id = session_id if session_id else created_local.strftime("%Y%m%d-000000")
        path_components.append(session_id)
        path_components.append(self.__get_data_file_stem(storage_handler_attributes.uuid))
        return pathlib.Path(*path_components)

    def __get_file_handler_factory_for_file(self, path: str) -> typing.Optional[StorageHandler.StorageHandlerFactoryLike]:
        for file_handler_factory in self._file_handler_factories:
            if file_handler_factory.is_matching(path):
                return file_handler_factory
        return None

    def __find_storage_handlers(self, directory: pathlib.Path | None, *, skip_trash: bool = True, is_load: bool = False) -> typing.Sequence[StorageHandler.StorageHandler]:
        # at load, for the data folder, the pending files found are deleted and the ready files replace their canonical
        # files first.
        absolute_file_paths = set()
        pending_file_paths = list[pathlib.Path]()
        ready_file_paths = list[pathlib.Path]()
        if directory and directory.exists():
            for file_path in directory.rglob("*"):
                if not skip_trash or file_path.parent.name != "trash":
                    if not file_path.name.startswith("."):
                        absolute_file_paths.add(str(file_path))
                    elif HDF5Handler.get_canonical_file_path(file_path):
                        pending_file_paths.append(file_path)
                    elif HDF5Handler.get_ready_canonical_file_path(file_path):
                        ready_file_paths.append(file_path)
        refused_ready_file_paths: typing.Mapping[str, tuple[pathlib.Path, str | None]] = dict()
        if is_load:
            self.__delete_pending_files(pending_file_paths)
            refused_ready_file_paths, waiting_file_paths = self.__complete_ready_files(ready_file_paths)
            # a data file which waits with its ready file for a later load isn't loaded now, even once it can be read.
            absolute_file_paths -= waiting_file_paths
        return self.__make_storage_handlers(absolute_file_paths, refused_ready_file_paths)

    def __delete_pending_files(self, pending_file_paths: typing.Sequence[pathlib.Path]) -> None:
        """Delete the pending files which a session left behind, at load, on the main thread.

        The canonical file beside each keeps the data item's previous data and the properties which describe it, since
        nothing writes it while a file is pending. A file this process has open isn't deleted. A delete which is refused
        is logged and left, and is tried again at the next load.
        """
        for pending_file_path in pending_file_paths:
            if not HDF5Handler.HDF5FileEntry.is_path_open(pending_file_path):
                try:
                    HDF5Handler.move_data_file(pending_file_path, None, reason="pending file discarded at load")
                except OSError as e:
                    logging.getLogger("loader").warning(f"Unable to delete pending data file {pending_file_path} ({e}).")
                    data_files_logger.debug("pending file discard at load refused: %s, error %s", pending_file_path, e)

    def __complete_ready_files(self, ready_file_paths: typing.Sequence[pathlib.Path]) -> tuple[typing.Mapping[str, tuple[pathlib.Path, str | None]], typing.AbstractSet[str]]:
        """Replace the canonical file of each ready file which a closed session left, at load, on the main thread.

        A ready file whose canonical file is gone, as when an earlier version removed its data item, is deleted, and so is
        one which isn't current. A ready file whose canonical file another program refuses to read stays, with its
        canonical file, for a later load. Returns the ready files whose replace is refused, each with the canonical file's
        stored modified time which it records, by the path of their canonical files, and the paths of the canonical files
        which wait with their ready files.
        """
        refused_ready_file_paths = dict[str, tuple[pathlib.Path, str | None]]()
        waiting_file_paths = set[str]()
        for ready_file_path in ready_file_paths:
            canonical_file_path = HDF5Handler.get_ready_canonical_file_path(ready_file_path)
            assert canonical_file_path is not None
            recorded_modified = self.__hdf5_handler_factory.read_ready_canonical_modified(ready_file_path)
            canonical_properties, is_refused = self.__hdf5_handler_factory.read_file_properties_unless_refused(canonical_file_path)
            if is_refused:
                # another program refuses the read, so the file may hold a change which an earlier version saved after the
                # close. both files stay, and a later load decides.
                logging.getLogger("loader").warning(f"Unable to read data file {canonical_file_path}, so {ready_file_path.name}, which an earlier close left, waits for a later load.")
                waiting_file_paths.add(str(canonical_file_path))
                continue
            if canonical_file_path.exists() and not self.__is_ready_file_current(recorded_modified, canonical_properties):
                try:
                    HDF5Handler.move_data_file(ready_file_path, None, reason="ready file not current, at load")
                    logging.getLogger("loader").warning(f"Discarded the new data of data file {canonical_file_path}, which an earlier close left in {ready_file_path.name}, "
                                                        "since the data file has changed since or the new data can't be read.")
                except OSError as e:
                    logging.getLogger("loader").warning(f"Unable to delete ready data file {ready_file_path} ({e}).")
                    data_files_logger.debug("ready file discard at load refused: %s, error %s", ready_file_path, e)
                continue
            try:
                if canonical_file_path.exists():
                    HDF5Handler.move_data_file(ready_file_path, canonical_file_path, replace=True, reason="ready file completed at load")
                else:
                    HDF5Handler.move_data_file(ready_file_path, None, reason="ready file discarded at load, its canonical file gone")
            except OSError as e:
                logging.getLogger("loader").warning(f"Unable to complete ready data file {ready_file_path} ({e}).")
                data_files_logger.debug("ready file at load refused: %s, error %s", ready_file_path, e)
                if canonical_file_path.exists():
                    refused_ready_file_paths[str(canonical_file_path)] = (ready_file_path, recorded_modified)
        return refused_ready_file_paths, waiting_file_paths

    def __is_ready_file_current(self, recorded_modified: str | None, canonical_properties: PersistentDictType | None) -> bool:
        # the conditions and their reasons are those which design/data_storage.md gives under Loading.
        if recorded_modified is None:
            return False
        if canonical_properties is None:
            return True
        return canonical_properties.get("version", 0) == DataItem.DataItem.writer_version and HDF5Handler.get_stored_modified_json(canonical_properties) == recorded_modified

    def __make_storage_handlers(self, absolute_file_paths: typing.AbstractSet[str], ready_file_paths: typing.Mapping[str, tuple[pathlib.Path, str | None]] | None = None) -> typing.Sequence[StorageHandler.StorageHandler]:
        # make a storage handler for each of the files which is a data file. a canonical file whose ready file refused the
        # replace at load gets a handler pending on the ready file, so that its data item loads the data saved last, and
        # the replace is tried again at each pass.
        storage_handlers = list()
        for file_handler_factory in self._file_handler_factories:
            for data_file in filter(file_handler_factory.is_matching, absolute_file_paths):
                try:
                    storage_handler: StorageHandler.StorageHandler
                    if ready_file_paths and (ready_file := ready_file_paths.get(data_file)) is not None:
                        storage_handler = self.__hdf5_handler_factory.make_pending(pathlib.Path(data_file), ready_file[0], ready_file[1])
                    else:
                        storage_handler = file_handler_factory.make(pathlib.Path(data_file))
                    assert storage_handler.is_valid
                    storage_handlers.append(storage_handler)
                except Exception as e:
                    logging.error("Exception reading file: %s", data_file)
                    logging.error(str(e))
                    raise
        return storage_handlers

    def rename_project(self, name: str) -> ProjectNameResult:
        """Renames the project file and data folder. See ProjectStorageSystem.rename_project.

        The returned ProjectNameResult.project_path will be the new project path.
        ProjectNameResult.error_messages will be empty when the rename was successful otherwise it will contain error message for the user, the exception is written separately to the logger.
        The project file and data folder (if the data folder exists) are attempted to be renamed.
        If the data folder did exist but failed be renamed then this will attempt to undo the renaming of the project file and return an error message.
        If undoing the renaming of the project file fails then the project file's name will have changed, but there will still be an error message.
        """
        self.load_properties()
        self.normalize_project_data_path()
        # normalize_project_data_path can set the data path to a non-existent directory instead of None, so if it doesn't exist we set it to None
        old_data_path = self.__project_data_path
        if old_data_path is None or not old_data_path.is_dir():
            old_data_path = None
        old_project_path = self.__project_path
        new_project_path = old_project_path.parent / f"{name}.nsproj"
        new_data_path = old_data_path.parent / f"{name} Data" if old_data_path else None

        if new_project_path.exists():
            return ProjectNameResult([_("Failed to rename project. Project file with target name already exists.")], self.__project_path)
        if new_data_path and new_data_path.exists():
            return ProjectNameResult([_("Failed to rename project. Project data folder with target name already exists.")], self.__project_path)

        try:
            self.__project_path = old_project_path.rename(new_project_path)
        except OSError as e:
            logging.exception("Failed to rename project. Renaming Project File gave an exception:\n" + str(e))
            return ProjectNameResult([_("Exception while renaming the Project File")], self.__project_path)

        error_messages = []
        try:
            # If the directory doesn't exist then don't try renaming it
            if old_data_path is not None and new_data_path is not None:
                self.__project_data_path = old_data_path.rename(new_data_path)
        except OSError as e:
            error_messages.append(_("Exception while renaming the Data Folder"))
            logging.exception("Failed to rename project. Renaming Data Folder gave an exception:\n" + str(e))
            try:  # Try to undo the rename of the project file when the data folder failed to rename
                if new_project_path.exists():
                    self.__project_path = new_project_path.rename(old_project_path)
            except OSError as e2:
                error_messages.append(_("WARNING: Project File and Data Folder names have diverged"))
                logging.exception("Failed to undo Data Folder rename. Renaming project file gave exception:\n" + str(e2))

        # Trigger the writing of the project_data_folders in the project file
        self._write_untransformed_properties(self._untransform_properties(self.get_properties()))
        return ProjectNameResult(error_messages, self.__project_path)


def check_file_project_name_is_available(name: str, directory: str) -> ProjectNameResult:
    """Check if the provided project name is available for use as a FileProjectStorageSystem project.

    Checks the base directory exists then checks that no existing project file or data folder is in that directory with the same name.
    Returns ProjectNameResult with the calculated project_path and error_messages.
    """
    error_messages: list[str] = []
    directory_path = pathlib.Path(directory)
    new_project_path = pathlib.Path(directory) / f"{name}.nsproj"
    if not directory_path.is_dir():
        error_messages.append(_("Base Directory") + f" \"{directory_path}\" " + _("doesn't exist"))
        return ProjectNameResult(error_messages, new_project_path)

    new_data_path = new_project_path.parent / f"{name} Data"
    new_project_path_exists = new_project_path.exists()
    data_path_exists = new_data_path.exists()
    if new_project_path_exists:
        error_messages.append(_("Project Name") + f" \"{new_project_path.name}\" " + _("already exists"))
    if data_path_exists:
        error_messages.append(_("Data Folder") + f" \"{new_data_path.stem}\" " + _("already exists"))

    return ProjectNameResult(error_messages, new_project_path)


class MemoryStorageHandler(StorageHandler.StorageHandler):

    def __init__(self, uuid_: str, data_properties_map: typing.Dict[str, PersistentDictType],
                 data_map: typing.Dict[str, _NDArray], data_read_event: Event.Event) -> None:
        self.__uuid = uuid_
        self.__data_properties_map = data_properties_map
        self.__data_map = data_map
        self.__data_read_event = data_read_event
        self._write_properties_count = 0

    def close(self) -> None:
        self.__uuid = typing.cast(str, None)
        self.__data_properties_map = typing.cast(typing.Dict[str, PersistentDictType], None)
        self.__data_map = typing.cast(typing.Dict[str, _NDArray], None)

    @property
    def factory(self) -> StorageHandler.StorageHandlerFactoryLike:
        return MemoryStorageHandlerFactory()

    @property
    def storage_handler_type(self) -> str:
        return "memory"

    @property
    def reference(self) -> str:
        return str(self.__uuid)

    @property
    def is_valid(self) -> bool:
        return True

    def read_properties(self) -> PersistentDictType:
        return copy.deepcopy(self.__data_properties_map.get(self.__uuid, dict()))

    def read_data(self) -> typing.Optional[_NDArray]:
        self.__data_read_event.fire(self.__uuid)
        return self.__data_map.get(self.__uuid)

    def write_properties(self, properties: PersistentDictType, file_datetime: datetime.datetime) -> None:
        self._write_properties_count += 1
        self.__data_properties_map[self.__uuid] = Utility.clean_dict(properties)

    def write_data(self, data: StorageHandler.StoredData, data_descriptor: DataAndMetadata.DataDescriptor, file_datetime: datetime.datetime) -> None:
        self.__data_map[self.__uuid] = numpy.copy(data)

    def reserve_data(self, data_shape: typing.Tuple[int, ...], data_dtype: numpy.typing.DTypeLike, data_descriptor: DataAndMetadata.DataDescriptor, file_datetime: datetime.datetime) -> None:
        self.__data_map[self.__uuid] = numpy.zeros(data_shape, data_dtype)

    def prepare_move(self) -> None:
        pass

    def remove(self) -> None:
        pass


class MemoryStorageHandlerFactory(StorageHandler.StorageHandlerFactoryLike):

    def get_storage_handler_type(self) -> str:
        return "memory"

    def is_matching(self, file_path: str) -> bool:
        return True

    def make(self, file_path: pathlib.Path) -> StorageHandler.StorageHandler:
        return MemoryStorageHandler(str(uuid.uuid4()), dict(), dict(), Event.Event())

    def make_path(self, file_path: pathlib.Path) -> str:
        return str(file_path)

    def get_extension(self) -> str:
        return ".memory"


class MemoryProjectStorageSystem(ProjectStorageSystem):

    def __init__(self, *, library_properties: typing.Optional[PersistentDictType] = None,
                 data_properties_map: typing.Optional[typing.Dict[str, PersistentDictType]] = None,
                 data_map: typing.Optional[typing.Dict[str, _NDArray]] = None,
                 trash_map: typing.Optional[typing.Dict[str, PersistentDictType]] = None,
                 data_read_event: typing.Optional[Event.Event] = None) -> None:
        super().__init__()
        self.__library_properties = library_properties if library_properties is not None else dict()
        self.__data_properties_map = data_properties_map if data_properties_map is not None else dict()
        self.__data_map = data_map if data_map is not None else dict()
        self.__trash_map = trash_map if trash_map is not None else dict()
        self._test_data_read_event = data_read_event or Event.Event()
        self._write_count = 0

    def _read_untransformed_properties(self) -> PersistentDictType:
        return copy.deepcopy(self.__library_properties)

    def _write_untransformed_properties(self, untransformed_properties: PersistentDictType) -> None:
        self._write_count += 1
        self.__library_properties.clear()
        self.__library_properties.update(untransformed_properties)

    def get_identifier(self) -> str:
        return "memory"

    def _get_storage_handler_factory(self, storage_handler_attributes: StorageHandler.StorageHandlerAttributes) -> StorageHandler.StorageHandlerFactoryLike:
        return MemoryStorageHandlerFactory()

    def _make_storage_handler(self, storage_handler_attributes: StorageHandler.StorageHandlerAttributes, file_handler: typing.Optional[StorageHandler.StorageHandlerFactoryLike] = None) -> MemoryStorageHandler:
        data_item_uuid_str = str(storage_handler_attributes.uuid)
        return MemoryStorageHandler(data_item_uuid_str, self.__data_properties_map, self.__data_map, self._test_data_read_event)

    def _find_storage_handlers(self) -> typing.Sequence[StorageHandler.StorageHandler]:
        storage_handlers = list()
        for key in sorted(self.__data_properties_map):
            self.__data_properties_map[key].setdefault("uuid", str(uuid.uuid4()))
            storage_handlers.append(MemoryStorageHandler(key, self.__data_properties_map, self.__data_map, self._test_data_read_event))
        return storage_handlers

    def _remove_storage_handler(self, storage_handler: StorageHandler.StorageHandler, *, safe: bool = False) -> None:
        storage_handler_reference = storage_handler.reference
        data = self.__data_map.pop(storage_handler_reference, None)
        properties = self.__data_properties_map.pop(storage_handler_reference)
        if safe:
            assert storage_handler_reference not in self.__trash_map
            self.__trash_map[storage_handler_reference] = {"data": data, "properties": properties}
        storage_handler.close()  # moving files in the storage handler requires it to be closed.

    def _replace_storage_handler(self, storage_handler: StorageHandler.StorageHandler, storage_handler_attributes: StorageHandler.StorageHandlerAttributes) -> StorageHandler.StorageHandler:
        new_storage_handler = self._make_storage_handler(storage_handler_attributes)
        # do not call _remove_storage_handler since everything has already been updated via side effects. sigh.
        return new_storage_handler

    def _restore_item(self, data_item_uuid: uuid.UUID) -> typing.Optional[PersistentDictType]:
        data_item_uuid_str = str(data_item_uuid)
        trash_entry = self.__trash_map.pop(data_item_uuid_str)
        assert data_item_uuid_str not in self.__data_properties_map
        assert data_item_uuid_str not in self.__data_map
        self.__data_properties_map[data_item_uuid_str] = Migration.transform_to_latest(trash_entry["properties"])
        self.__data_map[data_item_uuid_str] = trash_entry["data"]
        properties = self.__data_properties_map.get(data_item_uuid_str, dict())
        properties = Migration.transform_to_latest(properties)
        return properties

    def _prune(self) -> None:
        pass  # disabled for testing self.__trash_map = dict()

    def _is_storage_handler_named_for_data_item(self, storage_handler: StorageHandler.StorageHandler, data_item_uuid: uuid.UUID) -> bool:
        return storage_handler.reference == str(data_item_uuid)

    def _delete_duplicate_storage_handler(self, storage_handler: StorageHandler.StorageHandler, data_item_uuid: uuid.UUID) -> None:
        # memory storage keeps the duplicate entry; each load chooses the same entry over it.
        pass

    def _discard_removed_storage_handler(self, storage_handler: StorageHandler.StorageHandler) -> None:
        # memory storage never marks an entry removed.
        pass

    def _migrate_data_item(self, reader_info: ReaderInfo, index: int, count: int) -> typing.Optional[ReaderInfo]:
        storage_handler = reader_info.storage_handler
        properties = reader_info.properties
        properties = Utility.clean_dict(copy.deepcopy(properties) if properties else dict())
        if reader_info.changed_ref[0]:
            self.__data_properties_map[storage_handler.reference] = Migration.transform_from_latest(copy.deepcopy(properties))
        return reader_info

    def _migrate_library_properties(self, library_properties: PersistentDictType, reader_info_list: typing.List[ReaderInfo]) -> None:
        self.__library_properties.clear()
        self.__library_properties.update(library_properties)

        data_properties_map = dict()

        for reader_info in reader_info_list:
            data_item_properties = Utility.clean_dict(reader_info.properties if reader_info.properties else dict())
            if data_item_properties.get("version", 0) == DataItem.DataItem.writer_version:
                data_properties_map[reader_info.identifier] = data_item_properties

        def data_item_created(data_item_properties: typing.Tuple[str, PersistentDictType]) -> str:
            # created is a utc timestamp
            earliest_datetime = datetime.datetime.fromtimestamp(0, tz=datetime.timezone.utc).isoformat()
            return typing.cast(str, data_item_properties[1].get("created", earliest_datetime))

        data_properties_map = {k: v for k, v in sorted(data_properties_map.items(), key=data_item_created)}

        self.__data_properties_map.clear()
        self.__data_properties_map.update(data_properties_map)

    def _get_migration_stages(self) -> typing.Sequence[ProjectStorageSystemMigrationStage]:
        return [ProjectStorageSystemMigrationStage()]

    def _read_library_properties(self, migration_stage: ProjectStorageSystemMigrationStage) -> PersistentDictType:
        return copy.deepcopy(self.__library_properties)

    def normalize_project_data_path(self) -> None:
        pass

    def _find_data_items(self, migration_stage: ProjectStorageSystemMigrationStage) -> typing.Sequence[StorageHandler.StorageHandler]:
        return self._find_storage_handlers()


def make_file_persistent_storage_system(path: pathlib.Path) -> Persistence.PersistentStorageInterface:
    return FilePersistentStorageSystem(path)


def make_memory_persistent_storage_system() -> Persistence.PersistentStorageInterface:
    return MemoryPersistentStorageSystem()


def make_index_project_storage_system(project_path: pathlib.Path, *, large_format_size: int = DEFAULT_LARGE_FORMAT_SIZE,
                                      idle_file_delay: float = DEFAULT_IDLE_FILE_DELAY, pending_file_sync_delay: float = DEFAULT_PENDING_FILE_SYNC_DELAY,
                                      clock: typing.Callable[[], float] | None = None, hdf5_file_locking: bool = True, close_replace_timeout: float = DEFAULT_CLOSE_REPLACE_TIMEOUT,
                                      close_rename_timeout: float = DEFAULT_CLOSE_RENAME_TIMEOUT, close_retry_wait: typing.Callable[[float], None] = time.sleep,
                                      stuck_replace_delay: float = DEFAULT_STUCK_REPLACE_DELAY) -> ProjectStorageSystem:
    return FileProjectStorageSystem(project_path, large_format_size=large_format_size, idle_file_delay=idle_file_delay,
                                    pending_file_sync_delay=pending_file_sync_delay, clock=clock, hdf5_file_locking=hdf5_file_locking,
                                    close_replace_timeout=close_replace_timeout, close_rename_timeout=close_rename_timeout, close_retry_wait=close_retry_wait,
                                    stuck_replace_delay=stuck_replace_delay)


def make_folder_project_storage_system(project_folder_path: pathlib.Path) -> typing.Optional[ProjectStorageSystem]:
    for project_file, project_dir in FileProjectStorageSystem._get_migration_paths(project_folder_path):
        if project_file.exists():
            return FileProjectStorageSystem(project_file, project_dir)
    return None


def make_memory_project_storage_system(profile_context: typing.Any, _uuid: uuid.UUID, d: PersistentDictType) -> typing.Optional[Persistence.PersistentStorageInterface]:
    storage_system_uuid = d.get("uuid") or _uuid or uuid.uuid4()  # allow d to override project uuid for testing failures
    # the profile context must be valid here.
    new_project_properties = profile_context.x_project_properties.setdefault(storage_system_uuid,
                                                                             {"version": d.get("version", PROJECT_VERSION),
                                                                              "uuid": str(storage_system_uuid)})
    new_data_properties_map = profile_context.x_data_properties_map.setdefault(storage_system_uuid, dict())
    new_data_map = profile_context.x_data_map.setdefault(storage_system_uuid, dict())
    new_trash_map = profile_context.x_trash_map.setdefault(storage_system_uuid, dict())
    library_properties = d.get("project_properties", new_project_properties)
    data_properties_map = d.get("data_properties_map", new_data_properties_map)
    data_map = d.get("data_map", new_data_map)
    trash_map = d.get("trash_map", new_trash_map)
    if profile_context.project_properties is None:
        profile_context.project_properties = library_properties
    if profile_context.data_properties_map is None:
        profile_context.data_properties_map = data_properties_map
    if profile_context.data_map is None:
        profile_context.data_map = data_map
    if profile_context.trash_map is None:
        profile_context.trash_map = trash_map
    # each data read fires the profile context's data read event, so that tests can check which actions read data.
    return MemoryProjectStorageSystem(library_properties=library_properties, data_properties_map=data_properties_map, data_map=data_map, trash_map=trash_map, data_read_event=profile_context._test_data_read_event)
