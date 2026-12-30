"""Checks the `params` of each request against `openrpc/requests.json`.

The OpenRPC documents are the one description of the protocol, so the
daemon checks each request against the schema of the method in the
document, and the code checks only what a schema cannot say, such as a
setting that cannot change during a call.

Each schema error becomes one message in the words of the protocol, such as
`client is required` or `limit must be from 1 to 100`.
"""

import functools
import json
from importlib import resources

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError, best_match
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from .settings import RequestError

# The base of the URIs of the documents. events.json names schemas of
# requests.json by the relative reference "requests.json#/...", which
# resolves only against a hierarchical URI, not against a URN. Nothing
# fetches the URI: the registry holds both documents.
_BASE = "https://voice-agent.invalid/openrpc/"


@functools.cache
def document(name: str) -> dict:
    """Return one of the OpenRPC documents that the package holds."""
    return json.loads(resources.files("voice_agent.openrpc")
                      .joinpath(name).read_text())


@functools.cache
def _registry() -> Registry:
    return Registry().with_resources(
        (_BASE + name, Resource.from_contents(
            document(name), default_specification=DRAFT202012))
        for name in ("requests.json", "events.json"))


def _method_schema(name: str, index: int, method: dict) -> dict:
    """Return the schema of the `params` object of one method.

    Each parameter refers to the schema of the parameter inside the
    document, so that the references of the schema resolve in the document.
    """
    return {"type": "object", "additionalProperties": False,
            "required": [param["name"] for param in method.get("params", [])
                         if param.get("required")],
            "properties": {
                param["name"]: {"$ref": f"{_BASE}{name}#/methods/{index}"
                                        f"/params/{position}/schema"}
                for position, param in enumerate(method.get("params", []))}}


@functools.cache
def _validators(name: str) -> dict[str, Draft202012Validator]:
    """Return a validator of the `params` of each method of a document."""
    return {method["name"]: Draft202012Validator(
                _method_schema(name, index, method), registry=_registry())
            for index, method in enumerate(document(name)["methods"])}


def _required(error: ValidationError, path: str) -> str:
    missing = next(name for name in error.validator_value
                   if name not in error.instance)
    return f"{path}.{missing} is required" if path \
        else f"{missing} is required"


def _unknown(error: ValidationError, path: str) -> str:
    known = error.schema.get("properties", {})
    extra = next(name for name in error.instance if name not in known)
    return f'unknown field "{path}.{extra}"' if path \
        else f'unknown field "{extra}"'


def _range(error: ValidationError, path: str) -> str:
    low, high = error.schema.get("minimum"), error.schema.get("maximum")
    if low is not None and high is not None:
        return f"{path} must be from {low:g} to {high:g}"
    if low is not None:
        return f"{path} must be {low:g} or more"
    return f"{path} must be {high:g} or less"


def _enum(error: ValidationError, path: str) -> str:
    # Only the event filter names the keys of an object, by an enum under
    # propertyNames.
    if list(error.schema_path)[-2:] == ["propertyNames", "enum"]:
        return f'unknown event type "{error.instance}"'
    return f"{path} must be one of: " + ", ".join(
        str(value) for value in error.validator_value)


def _pattern(error: ValidationError, path: str) -> str:
    title = error.schema.get("title")
    return f"{path} must be {title}" if title is not None \
        else f"{path} is not valid: {error.message}"


# The message of each kind of schema error, by the keyword that failed.
_MESSAGES = {
    "required": _required,
    "additionalProperties": _unknown,
    "type": lambda _error, path: f"{path} has the wrong type",
    "oneOf": lambda _error, path: f"{path} has the wrong type",
    "anyOf": lambda _error, path: f"{path} has the wrong type",
    "minimum": _range,
    "maximum": _range,
    "enum": _enum,
    "minLength": lambda _error, path: f"{path} must not be empty",
    "pattern": _pattern,
}


def _message(error: ValidationError) -> str:
    """Return the message of one schema error, naming the parameter by its
    path, such as `audio.output_mode`."""
    # An event type holds dots, so a key with a dot takes quotes, as in
    # event."call.state".x.
    path = ".".join(f'"{part}"' if "." in str(part) else str(part)
                    for part in error.absolute_path)
    message = _MESSAGES.get(error.validator)
    return message(error, path) if message is not None \
        else f"{path} is not valid: {error.message}"


@functools.cache
def _result_validators() -> dict[str, Draft202012Validator]:
    """Return a validator of the `result` of each method of requests.json."""
    return {method["name"]: Draft202012Validator(
                {"$ref": f"{_BASE}requests.json#/methods/{index}/result"
                         "/schema"}, registry=_registry())
            for index, method in enumerate(document("requests.json")
                                           ["methods"])}


def result_check(method: str, result) -> None:
    """Raise `RequestError` when the `result` of a reply does not match the
    schema of `method` in requests.json."""
    error = best_match(_result_validators()[method].iter_errors(result))
    if error is not None:
        raise RequestError(f"the result of {method} does not match "
                           f"requests.json: {_message(error)}")


@functools.cache
def _summary_validator() -> Draft202012Validator:
    return Draft202012Validator(
        {"$ref": f"{_BASE}requests.json#/components/schemas/CallSummary"},
        registry=_registry())


def summary_check(entry: dict) -> None:
    """Raise `RequestError` when a `call.list` entry does not match the
    `CallSummary` schema, as the entry of a call log in an older format
    does."""
    error = best_match(_summary_validator().iter_errors(entry))
    if error is not None:
        raise RequestError(_message(error))


def params_check(name: str, method: str, params: dict) -> None:
    """Raise `RequestError` when `params` does not match the schema of
    `method` in the document `name`. An unknown method passes."""
    validator = _validators(name).get(method)
    if validator is None:
        return
    # `best_match` picks the error deepest in the parameters, which names
    # the parameter that the client got wrong.
    error = best_match(validator.iter_errors(params))
    if error is not None:
        raise RequestError(_message(error))
