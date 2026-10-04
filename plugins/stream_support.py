"""Type-preserving async stream delegation for the pinned SDK's adapters."""
from __future__ import annotations
from weakref import WeakValueDictionary


class _StreamDelegate:
    def __getattribute__(self, name):
        if name.startswith("_applypilot_") or name in {
            "__aiter__", "__anext__", "aclose", "close", "__aenter__", "__aexit__", "__class__"}:
            return object.__getattribute__(self, name)
        return getattr(object.__getattribute__(self, "_applypilot_source"), name)

    def __setattr__(self, name, value):
        if name.startswith("_applypilot_"):
            object.__setattr__(self, name, value)
        else:
            setattr(object.__getattribute__(self, "_applypilot_source"), name, value)

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self._applypilot_iterator.__anext__()

    async def aclose(self):
        await self._applypilot_close()

    async def close(self):
        await self._applypilot_close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self._applypilot_close()


_delegate_types = WeakValueDictionary()


def delegate_stream(source, iterator, close):
    """Keep isinstance checks and SDK attributes without initializing a second stream.

    Async generators cannot be subclassed; their callers only need the iterator
    protocol. SDK stream classes retain their original type through a subclass.
    """
    original_type = type(source)
    wrapped_type = _delegate_types.get(original_type)
    if wrapped_type is None:
        try:
            wrapped_type = original_type if issubclass(original_type, _StreamDelegate) else type(
                "Managed" + original_type.__name__, (_StreamDelegate, original_type), {})
        except TypeError:
            wrapped_type = _StreamDelegate
        _delegate_types[original_type] = wrapped_type
    wrapped = object.__new__(wrapped_type)
    wrapped._applypilot_source = source
    wrapped._applypilot_iterator = iterator
    wrapped._applypilot_close = close
    return wrapped
