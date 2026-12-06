from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Mapping
from typing import Annotated, Any, get_args, get_origin

from pydantic import BaseModel
from pydantic.fields import FieldInfo

from onefig._errors import FROZEN_HINT, FrozenConfigError
from onefig._union import UnionInfo, field_types, is_config_class, union_info


def apply_overrides(
    model: BaseModel,
    args: dict[str, Any],
    *,
    strict: bool = True,
) -> None:
    """Update ``model`` in place with values from a flat override mapping.

    Keys may be full dotted paths (e.g. ``"optimizer.lr"``) or unambiguous
    suffix subpaths, including the bare leaf (e.g. ``"lr"``). Shorter/base
    paths take precedence. Paths may descend through nested models and through
    plain dataclass fields (e.g. a dataclass held by a tagged union).

    A tagged union's tag path (e.g. ``"optimizer.name"``) switches the variant:
    a new tag resets that node to the new variant's defaults, and the other keys
    resolve against the new variant, so ``optimizer.name=sgd momentum=0.5``
    works in either order. Re-sending the current tag keeps the node's values.

    Tags resolve outermost first, so a tag inside a union names a variant of
    the union its parent switches to.

    The tag may also be left implied: a key that names the union and a field of
    only one variant (``optimizer.momentum=0.5``, but not a bare ``momentum``)
    switches to that variant, as if its tag had been given. A key the current
    variant already has never switches. Every other key into the union must then
    be a field of that variant too, and no union inside it may be set in the same
    command; otherwise the tag has to be given explicitly. A union around it may
    be, when its own tag is given (``scheduler.name=linear warmup.steps=100``).

    An optional union is cleared with ``path=null``, its full path only, which
    accepts no other value and cannot be combined with keys inside it.

    All overrides are merged into the config and validated in a **single
    pass**, so a ``model_validator`` (e.g. a cross-field ``lo < hi`` check)
    always sees the fully-applied config, never a half-updated intermediate.
    The outcome is therefore independent of the order the keys are given.

    Args:
        model: A Pydantic model instance to mutate.
        args: Flat mapping of override keys to values.
        strict: If ``True`` (default), unknown keys raise. If ``False``,
            unknown keys are silently skipped.

    Raises:
        ValueError: If a leaf-name key matches multiple paths, (when ``strict``)
            a key matches no path, keys imply a variant unclearly, or a cleared
            union is given a value or also set.
        FrozenConfigError: If ``model`` is frozen.
        pydantic.ValidationError: If the merged config fails validation,
            including a switch to an unknown tag.
    """
    data = model.model_dump()
    pending = dict(args)
    switched: dict[str, type] = {}  # node path -> the variant it switches to
    named: dict[str, Any] = {}  # node path -> the tag given for it
    unknown_tag = False
    while True:
        # Outermost first: an inner tag names a variant of the switched parent.
        candidates = resolve_keys(model, switched=switched)
        unions = _tag_paths(model, switched)
        found = {}
        for key in pending:
            paths = candidates.get(key)
            if paths is not None and len(paths) == 1 and paths[0] in unions:
                found[key] = paths[0]
        if not found:
            break
        _check_unfrozen(model)
        depth = min(path.count(".") for path in found.values())
        for key, path in found.items():
            if path.count(".") != depth:
                continue
            node_path, tag = path.rsplit(".", 1)
            new_tag = named[node_path] = pending.pop(key)
            if _current_tag(data, node_path, tag) != new_tag:
                _assign_in_mapping(data, node_path.split("."), {tag: new_tag})
                variant = unions[path].variants.get(new_tag)
                if variant is None:
                    unknown_tag = True
                else:
                    switched[node_path] = variant

    live = candidates
    implied = _implied_variants(model, pending, live, switched, named)
    if unknown_tag:  # reported as the validation error
        type(model).model_validate(data)
    if implied:
        _check_unfrozen(model)
        for node_path, (info, tag) in implied.items():
            _assign_in_mapping(data, node_path.split("."), {info.tag: tag})
            switched[node_path] = info.variants[tag]
        live = resolve_keys(model, switched=switched)
        _check_not_rerouted(pending, candidates, live)
    resolved = _resolve_override_paths(live, pending, strict=strict)
    _check_cleared(model, switched, resolved, [*named, *switched])
    if not resolved and not named:
        return
    _check_unfrozen(model)
    # Merge every override into a plain mapping, then re-validate the whole config
    # once, so cross-field validators run against the final merged state and the
    # result does not depend on override order.
    for path, value in resolved:
        _assign_in_mapping(data, path.split("."), value)
    validated = type(model).model_validate(data)
    for name in type(model).model_fields:
        object.__setattr__(model, name, getattr(validated, name))
    fields_set = set(validated.__pydantic_fields_set__)
    object.__setattr__(model, "__pydantic_fields_set__", fields_set)


def _check_unfrozen(model: BaseModel) -> None:
    if getattr(model, "_frozen", False):
        raise FrozenConfigError(
            f"Cannot apply overrides: config is frozen. {FROZEN_HINT}"
        )


def _resolve_override_paths(
    candidates: dict[str, list[str]], args: dict[str, Any], *, strict: bool
) -> list[tuple[str, Any]]:
    """Resolve each override key to its single full dotted path.

    Returns ``(path, value)`` pairs. Raises on an ambiguous leaf key, or (when
    ``strict``) an unknown key; otherwise skips unknown keys.
    """
    resolved: list[tuple[str, Any]] = []
    for key, value in args.items():
        paths = candidates.get(key)
        if paths is None:
            if strict:
                raise ValueError(f"Override key {key!r} not found in config schema.")
            continue
        if len(paths) > 1:
            conflicts = ", ".join(paths)
            raise ValueError(
                f"Ambiguous override key {key!r}: matches {conflicts}. "
                "Use the full dotted path instead."
            )
        resolved.append((paths[0], value))
    return resolved


def _implied_variants(
    model: BaseModel,
    keys: Mapping[str, Any],
    live: dict[str, list[str]],
    switched: Mapping[str, type],
    named: Mapping[str, Any],
) -> dict[str, tuple[UnionInfo, str]]:
    """Map each union node whose variant the override keys imply to its new tag.

    A key no current variant has, that names a union and a field of exactly one of
    its variants, implies that variant. ``live`` resolves keys against the tree as
    switched so far, and ``named`` holds the tags given explicitly.

    Raises:
        ValueError: If keys imply different variants of one node, a key implies a
            variant other than the one named, a key has no single variant, or
            another union inside the implied one is also set.
    """
    nodes = _variant_fields(model, switched)
    owners = _owners(nodes)

    picks: dict[str, tuple[str, str]] = {}  # node -> (tag, the key that implied it)
    unresolved = [key for key in keys if key not in live and key in owners]
    for key in unresolved:
        tags = {(node, tag) for node, _, tag in owners[key]}
        if len(tags) != 1:
            continue  # held by several variants: settled by the other keys, if any
        ((node, tag),) = tags
        info = nodes[node][0]
        picked = picks.get(node)
        if picked is not None and picked[0] != tag:
            raise ValueError(
                f"Override keys {picked[1]!r} and {key!r} are fields of different "
                f"variants of {node!r} ({picked[0]!r} and {tag!r}), and no variant "
                f"has both. Set {node}.{info.tag}=<tag> explicitly."
            )
        if node in named and named[node] != tag:
            raise ValueError(
                f"Override key {key!r} is a field of the {tag!r} variant of "
                f"{node!r}, but {node}.{info.tag}={named[node]!r} was given."
            )
        picks[node] = (tag, key)

    for key in unresolved:
        if not any(node in picks for node, _, _ in owners[key]):
            paths = sorted({f"{node}.{rel}" for node, rel, _ in owners[key]})
            if len(paths) > 1:
                raise ValueError(
                    f"Ambiguous override key {key!r}: matches {', '.join(paths)}. "
                    "Use the full dotted path instead."
                )
            variants = ", ".join(sorted({repr(tag) for _, _, tag in owners[key]}))
            node = owners[key][0][0]
            raise ValueError(
                f"Override key {key!r} is a field of more than one variant of "
                f"{node!r} ({variants}). Set {node}.{nodes[node][0].tag}=<tag> "
                "explicitly."
            )
    # Outermost first, so an error names the variant the user has to give. A union
    # around this one may be named explicitly; none inside it may be set.
    busy = {*named, *switched, *picks}
    for node in sorted(picks, key=lambda n: n.count(".")):
        tag, picker = picks[node]
        tag_field = nodes[node][0].tag
        other = next((b for b in busy if b.startswith(f"{node}.")), None)
        if other is None:  # a key set inside a union nested in this one
            other = next(
                (
                    inner
                    for key in keys
                    for path in live.get(key, ())[:1]
                    for inner in nodes
                    if inner.startswith(f"{node}.") and path.startswith(f"{inner}.")
                ),
                None,
            )
        if other is not None:
            raise ValueError(
                f"Override key {picker!r} implies the {tag!r} variant of {node!r}, "
                f"but the union {other!r} inside it is set in the same command. "
                f"Set {node}.{tag_field}=<tag> explicitly."
            )
    for node, (tag, picker) in picks.items():
        for key in keys:
            rel = _field_under(key, node, live, owners)
            if rel is not None and rel not in nodes[node][1][tag]:
                holders = ", ".join(repr(t) for t in _holding(nodes, node, rel))
                raise ValueError(
                    f"Override keys {picker!r} and {key!r} cannot be set together: "
                    f"{picker!r} is a field only of the {tag!r} variant of {node!r}, "
                    f"and {key!r} is not (it is a field of {holders or 'none'}). "
                    f"Set {node}.{nodes[node][0].tag}=<tag> explicitly."
                )
    return {node: (nodes[node][0], tag) for node, (tag, _) in picks.items()}


def _check_not_rerouted(
    keys: Mapping[str, Any],
    before: dict[str, list[str]],
    after: dict[str, list[str]],
) -> None:
    """Refuse a key that an implied variant switch moves to another field."""
    for key in keys:
        old, new = before.get(key), after.get(key)
        if old and new and len(old) == 1 and len(new) == 1 and old != new:
            raise ValueError(
                f"Override key {key!r} names {old[0]!r}, but {new[0]!r} once the "
                "implied variants switch. Use the full dotted path instead."
            )


def _variant_fields(
    model: BaseModel, switched: Mapping[str, type]
) -> dict[str, tuple[UnionInfo, dict[str, set[str]]]]:
    """Map every tagged-union node to its info and each variant's field paths."""
    out: dict[str, tuple[UnionInfo, dict[str, set[str]]]] = {}
    for tag_path, info in _iter_full_paths(model, "", switched):
        if not isinstance(info, UnionInfo):
            continue
        out[tag_path.rsplit(".", 1)[0]] = (
            info,
            {
                tag: {
                    rel
                    for rel, sub in _iter_full_paths(variant, "", {})
                    if sub is None and rel != info.tag
                }
                for tag, variant in info.variants.items()
            },
        )
    return out


def _variant_keys(
    nodes: dict[str, tuple[UnionInfo, dict[str, set[str]]]],
) -> dict[str, list[tuple[str, str]]]:
    """Map each key that names a union and a variant field to its ``(node, field)``.

    A key is the field path under any suffix of the node's path that keeps the
    node's own segment (``warmup.steps`` and ``scheduler.warmup.steps``).
    """
    out: dict[str, dict[tuple[str, str], None]] = {}
    for node, (_, fields) in nodes.items():
        segments = node.split(".")
        for rel in set().union(*fields.values()):
            for start in range(len(segments)):
                key = ".".join([*segments[start:], rel])
                out.setdefault(key, {})[(node, rel)] = None
    return {key: list(places) for key, places in out.items()}


def _owners(
    nodes: dict[str, tuple[UnionInfo, dict[str, set[str]]]],
) -> dict[str, list[tuple[str, str, str]]]:
    """Map each key into a union's variants to the ``(node, field, tag)`` it names.

    A key that is a full path names only that path, as full paths beat suffixes.
    """
    owners = {}
    for key, places in _variant_keys(nodes).items():
        exact = [(node, rel) for node, rel in places if f"{node}.{rel}" == key]
        owners[key] = [
            (node, rel, tag)
            for node, rel in exact or places
            for tag in _holding(nodes, node, rel)
        ]
    return owners


def _holding(
    nodes: dict[str, tuple[UnionInfo, dict[str, set[str]]]], node: str, rel: str
) -> list[str]:
    """The tags of ``node``'s variants that have the field ``rel``."""
    return [tag for tag, fields in nodes[node][1].items() if rel in fields]


def _field_under(
    key: str,
    node: str,
    live: dict[str, list[str]],
    owners: dict[str, list[tuple[str, str, str]]],
) -> str | None:
    """The field path ``key`` addresses inside ``node``, if it addresses one."""
    paths = live.get(key)
    if paths is not None and len(paths) == 1:
        if paths[0].startswith(f"{node}."):
            return paths[0][len(node) + 1 :]
        return None
    return next((rel for n, rel, _ in owners.get(key, ()) if n == node), None)


def implied_keys(model: BaseModel) -> dict[str, str]:
    """Map every key that implies a tagged-union variant on its own to its full path.

    Such a key names a union and a field that only one of its variants has, and
    that the current variant lacks.
    """
    live = resolve_keys(model)
    out: dict[str, str] = {}
    for key, owners in _owners(_variant_fields(model, {})).items():
        if key not in live and len({(node, tag) for node, _, tag in owners}) == 1:
            node, rel, _ = owners[0]
            out[key] = f"{node}.{rel}"
    return out


def _check_cleared(
    model: BaseModel,
    switched: Mapping[str, type],
    resolved: list[tuple[str, Any]],
    touched: list[str],
) -> None:
    """Refuse a clear path given a value, or a node cleared while set inside.

    ``touched`` holds the union nodes whose tag this command sets.
    """
    walked = list(_iter_full_paths(model, "", switched))
    tag_fields = {
        path.rsplit(".", 1)[0]: info.tag
        for path, info in walked
        if isinstance(info, UnionInfo)
    }
    clear = {path for path, info in walked if info is _CLEAR}
    for path, value in resolved:
        if path in clear and value is not None:
            raise ValueError(
                f"{path!r} only accepts null, which clears it; choose a variant "
                f"with {path}.{tag_fields.get(path, 'name')}=<tag> instead."
            )
    paths = [path for path, _ in resolved]
    paths += [f"{node}.{tag_fields.get(node, 'name')}" for node in touched]
    for cleared, value in resolved:
        if value is not None:
            continue
        inside = next((p for p in paths if p.startswith(f"{cleared}.")), None)
        if inside is not None:
            raise ValueError(
                f"{cleared}=null clears {cleared!r}, so {inside!r} cannot be set "
                "in the same command."
            )


def _get_in_mapping(data: dict[str, Any], path: list[str]) -> Any:
    cursor: Any = data
    for key in path:
        if not isinstance(cursor, dict):
            return None
        cursor = cursor.get(key)
    return cursor


def _current_tag(data: dict[str, Any], node_path: str, tag: str) -> Any:
    node = _get_in_mapping(data, node_path.split("."))
    return node.get(tag) if isinstance(node, dict) else None


def _assign_in_mapping(data: dict[str, Any], path: list[str], value: Any) -> None:
    """Set ``value`` at the nested ``path`` inside the mapping ``data``, in place.

    Missing or unset (``None``) intermediate nodes become empty mappings, so a
    path into a just-switched variant, or an unset optional model, can be set.
    """
    cursor = data
    for key in path[:-1]:
        if not isinstance(cursor.get(key), dict):
            cursor[key] = {}
        cursor = cursor[key]
    cursor[path[-1]] = value


def resolve_keys(
    model: BaseModel, *, switched: Mapping[str, type] | None = None
) -> dict[str, list[str]]:
    """Map every accepted user-input key to its candidate full paths.

    Each full dotted path maps to itself. Each *suffix subpath* of a full path
    (its trailing segments, e.g. ``c`` and ``b.c`` for ``a.b.c``) also maps to
    it, unless the suffix is itself a full path -- then that shorter/base path
    takes precedence. A suffix shared by more than one full path is ambiguous
    (``len > 1``) and fails at apply time. An optional tagged union's own path,
    which clears it, is accepted only in full and only when no other key has it.

    Args:
        model: Pydantic model whose fields define the path namespace.
        switched: Node paths whose tagged-union variant is being switched,
            mapped to the new variant class; their paths come from that class
            instead of the live value.

    Returns:
        Mapping from override key to a list of candidate dotted paths
        (``len == 1`` means unambiguous).
    """
    walked = list(_iter_full_paths(model, "", switched or {}))
    # A union whose tag is a Literal field yields its tag path twice: once as the
    # tag, once as that field.
    full_paths = list(
        dict.fromkeys(path for path, info in walked if info is not _CLEAR)
    )
    full_set = set(full_paths)

    out: dict[str, list[str]] = {p: [p] for p in full_paths}
    for path in full_paths:
        segments = path.split(".")
        for start in range(1, len(segments)):  # every proper trailing suffix
            suffix = ".".join(segments[start:])
            if suffix in full_set:
                continue  # a shorter/base path owns this key; it wins
            out.setdefault(suffix, []).append(path)
    for path, info in walked:
        if info is _CLEAR:
            out.setdefault(path, [path])  # only the exact path, and only if free
    return out


def _tag_paths(
    model: BaseModel, switched: Mapping[str, type] | None = None
) -> dict[str, UnionInfo]:
    """Map the tag path of every tagged-union field (``optimizer.name``) to its info."""
    return {
        path: info
        for path, info in _iter_full_paths(model, "", switched or {})
        if isinstance(info, UnionInfo)
    }


_LEAF = object()


class _Clear:
    """Marks an optional tagged union's own path, which ``path=null`` clears."""


_CLEAR = _Clear()


def _children(node: Any) -> list[tuple[str, Any, UnionInfo | None, bool]] | None:
    """Return ``(name, child, union info, nullable)`` per field of a structured node.

    A node is a live model or dataclass instance, or a model or dataclass *class*
    (a just-switched variant, whose children come from its field annotations).
    Anything else is a leaf (``None``). ``nullable`` marks a tagged union that
    also accepts ``None``.
    """
    if isinstance(node, type):
        if issubclass(node, BaseModel):
            return [
                (name, _class_child(f.annotation), *_union_of(f))
                for name, f in node.model_fields.items()
            ]
        if dataclasses.is_dataclass(node):
            return [
                (name, _class_child(annotation), *_union_of(annotation))
                for name, annotation in field_types(node).items()
            ]
        return None
    if isinstance(node, BaseModel):
        return [
            (name, getattr(node, name), *_union_of(f))
            for name, f in type(node).model_fields.items()
        ]
    if dataclasses.is_dataclass(node):
        return [
            (name, getattr(node, name), *_union_of(annotation))
            for name, annotation in field_types(type(node)).items()
        ]
    return None


def _union_of(field: Any) -> tuple[UnionInfo | None, bool]:
    """A field's tagged-union info, and whether that union also accepts ``None``."""
    info = union_info(field)
    if info is None:
        return None, False
    annotation = field.annotation if isinstance(field, FieldInfo) else field
    if get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    return info, type(None) in get_args(annotation)


def _class_child(annotation: Any) -> Any:
    """A nested model or dataclass class is walked; any other annotation is a leaf."""
    return annotation if is_config_class(annotation) else _LEAF


def _iter_full_paths(
    node: Any, prefix: str, switched: Mapping[str, type]
) -> Iterator[tuple[str, UnionInfo | _Clear | None]]:
    """Yield ``(path, info)`` for every leaf and every tagged-union tag path.

    Values are read from the live instance, so a tagged union contributes the
    fields of its current variant (or of the variant in ``switched``), plus its
    tag path, whose ``info`` is the union's :class:`UnionInfo`. An optional union
    also yields its own path, with ``_CLEAR``.
    """
    children = _children(node)
    if children is None:
        yield prefix[:-1], None  # strip the trailing separator left by the parent
        return
    for name, child, info, nullable in children:
        path = f"{prefix}{name}"
        if info is not None:
            yield f"{path}.{info.tag}", info
            if nullable:
                yield path, _CLEAR  # an optional union is cleared with ``path=null``
            child = switched.get(path, child)
            if child is None or child is _LEAF:
                continue  # an unset optional union, or one inside a switched class
        yield from _iter_full_paths(child, f"{path}.", switched)
