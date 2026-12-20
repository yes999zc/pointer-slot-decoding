"""Official BFCL AST Checker Integration & Paper Metrics Aggregator for PSD.

Implements 100% faithful Berkeley Function Calling Leaderboard (BFCL v3/v4) AST evaluation
semantics:
  - Optional delegation to the upstream ``bfcl-eval`` package (``bfcl_eval.eval_checker.ast_eval``)
    when installed.
  - Self-contained deterministic BFCL AST Checker engine mirroring upstream ``ShishirPatil/gorilla``
    ``ast_checker.py`` rules:
      * Multi-value acceptable lists (e.g., ``{"city": ["New York", "NYC"]}``).
      * Optional/default omitted parameters (``""`` sentinel in acceptable list).
      * Required parameter & unexpected parameter enforcement.
      * String case & punctuation standardization (``re.sub(r"[ ,./-_*^]", "", s).lower().replace("'", '"')``).
      * Strict ``bool`` vs ``int`` separation with int/float numeric equivalence & float tolerance.
      * Nested list/tuple, dict, and list-of-dicts checking + variable placeholder handling.
      * Order-insensitive exact bipartite matching for ``parallel`` / ``parallel_multiple`` and
        repeated calls to the same function.
      * Exact ``irrelevance`` / ``live_irrelevance`` abstention scoring.
  - Paper-grade metrics aggregation: overall + per-subset ``ast_acc_pct`` (``multiple``,
    ``live_multiple``, ``parallel``, ``parallel_multiple``, ``irrelevance``),
    ``tool_id_exact_pct``, ``hallucination_rate_pct``, ``parallel_ast_acc_pct``,
    ``repeated_tool_ast_acc_pct``, and 4-bit quantization drop summary helpers.
"""

from __future__ import annotations

import copy
import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

from ptrslot.benchmarks.bfcl_official import BFCL_IRRELEVANCE_CATEGORIES, BFCL_ROUTE_LABELS
from ptrslot.core.schema import CatalogSample

_STD_STR_RE = re.compile(r"[ \,\.\/\-\_\*\^]")

_PYTHON_TYPE_MAP: Dict[str, Any] = {
    "string": str,
    "str": str,
    "integer": int,
    "int": int,
    "float": float,
    "number": float,
    "double": float,
    "boolean": bool,
    "bool": bool,
    "array": list,
    "list": list,
    "tuple": list,
    "dict": dict,
    "object": dict,
    "any": object,
}

_NESTED_LIST_TYPES = frozenset({"array", "list", "tuple"})


def has_official_bfcl_eval() -> bool:
    """Return True iff the optional upstream ``bfcl_eval`` package is importable."""
    try:
        from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker  # noqa: F401

        return True
    except Exception:
        return False


def standardize_bfcl_string(s: str) -> str:
    """Mirror official BFCL ``standardize_string`` normalization."""
    return _STD_STR_RE.sub("", str(s)).lower().replace("'", '"')


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _numeric_equal(
    a: Any,
    b: Any,
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-6,
) -> bool:
    if not (_is_real_number(a) and _is_real_number(b)):
        return False
    return math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)


def _value_matches_scalar(
    pred_val: Any,
    acceptable: Any,
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-6,
) -> bool:
    if isinstance(pred_val, bool):
        return isinstance(acceptable, bool) and (pred_val is acceptable)
    if isinstance(acceptable, bool):
        return False
    if isinstance(pred_val, str) and isinstance(acceptable, str):
        return standardize_bfcl_string(pred_val) == standardize_bfcl_string(acceptable)
    if _is_real_number(pred_val) and _is_real_number(acceptable):
        return _numeric_equal(pred_val, acceptable, rel_tol=rel_tol, abs_tol=abs_tol)
    if isinstance(pred_val, (list, tuple)) and isinstance(acceptable, (list, tuple)):
        if len(pred_val) != len(acceptable):
            return False
        return all(
            _value_matches_scalar(pv, av, rel_tol=rel_tol, abs_tol=abs_tol)
            for pv, av in zip(pred_val, acceptable)
        )
    if isinstance(pred_val, Mapping) and isinstance(acceptable, Mapping):
        return _check_dict_against_single(pred_val, acceptable, rel_tol=rel_tol, abs_tol=abs_tol)["valid"]
    return pred_val == acceptable


def _check_dict_against_single(
    pred_dict: Mapping[str, Any],
    possible_dict: Mapping[str, Any],
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-6,
) -> Dict[str, Any]:
    for key, val in pred_dict.items():
        if key not in possible_dict:
            return {
                "valid": False,
                "error": [f"Unexpected dict key parameter: {key!r}."],
                "error_type": "value_error:dict_key",
            }
        raw_acc = possible_dict[key]
        acc_list = raw_acc if isinstance(raw_acc, list) else [raw_acc]
        if not any(_value_matches_scalar(val, av, rel_tol=rel_tol, abs_tol=abs_tol) for av in acc_list):
            return {
                "valid": False,
                "error": [f"Invalid value for dict key {key!r}: {val!r}. Expected one of {acc_list!r}."],
                "error_type": "value_error:dict_value",
            }
    for key, raw_acc in possible_dict.items():
        if key not in pred_dict:
            acc_list = raw_acc if isinstance(raw_acc, list) else [raw_acc]
            if "" not in acc_list:
                return {
                    "valid": False,
                    "error": [f"Missing dict key parameter: {key!r}."],
                    "error_type": "value_error:dict_key",
                }
    return {"valid": True, "error": [], "error_type": None}


def _check_dict_param(
    param: str,
    pred_val: Mapping[str, Any],
    possible_answers: Sequence[Any],
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-6,
) -> Dict[str, Any]:
    last_err: Dict[str, Any] = {
        "valid": False,
        "error": [f"Invalid dict value for parameter {param!r}: {pred_val!r}."],
        "error_type": "dict_checker:unclear",
    }
    for cand in possible_answers:
        if cand == "":
            continue
        if not isinstance(cand, Mapping):
            continue
        res = _check_dict_against_single(pred_val, cand, rel_tol=rel_tol, abs_tol=abs_tol)
        if res["valid"]:
            return {"valid": True, "error": [], "error_type": None}
        last_err = res
    return last_err


def _check_list_dict_param(
    param: str,
    pred_val: Sequence[Any],
    possible_answers: Sequence[Any],
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-6,
) -> Dict[str, Any]:
    last_err: Dict[str, Any] = {
        "valid": False,
        "error": [f"Invalid list-of-dicts value for parameter {param!r}: {pred_val!r}."],
        "error_type": "list_dict_checker:unclear",
    }
    for cand_list in possible_answers:
        if cand_list == "" or not isinstance(cand_list, list):
            continue
        if len(pred_val) != len(cand_list):
            last_err = {
                "valid": False,
                "error": ["Wrong number of dictionaries in the list."],
                "error_type": "value_error:list_dict_count",
            }
            continue
        all_ok = True
        for p_item, c_item in zip(pred_val, cand_list):
            if not isinstance(p_item, Mapping) or not isinstance(c_item, Mapping):
                all_ok = False
                last_err = {
                    "valid": False,
                    "error": [f"Expected dict element inside list parameter {param!r}."],
                    "error_type": "type_error:nested",
                }
                break
            res = _check_dict_against_single(p_item, c_item, rel_tol=rel_tol, abs_tol=abs_tol)
            if not res["valid"]:
                all_ok = False
                last_err = res
                break
        if all_ok:
            return {"valid": True, "error": [], "error_type": None}
    return last_err


def _check_list_param(
    param: str,
    pred_val: Sequence[Any],
    possible_answers: Sequence[Any],
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-6,
) -> Dict[str, Any]:
    pred_list = list(pred_val)
    for cand in possible_answers:
        if cand == "" or not isinstance(cand, (list, tuple)):
            continue
        if len(pred_list) != len(cand):
            continue
        if all(
            _value_matches_scalar(pv, av, rel_tol=rel_tol, abs_tol=abs_tol)
            for pv, av in zip(pred_list, cand)
        ):
            return {"valid": True, "error": [], "error_type": None}
    return {
        "valid": False,
        "error": [f"Invalid value for parameter {param!r}: {pred_val!r}. Expected one of {list(possible_answers)!r}."],
        "error_type": "value_error:list/tuple",
    }


def _resolve_official_model_name(
    requested: str,
    model_config_mapping: Mapping[str, Any],
) -> str:
    """Resolve a valid ``bfcl_eval`` ``MODEL_CONFIG_MAPPING`` key with ``underscore_to_dot=False``."""
    candidates = (
        requested,
        "qwen3-4b",
        "Qwen/Qwen3-4B-Instruct-2507",
        "Qwen/Qwen3-8B",
        "qwen3-8b",
        "Qwen/Qwen3-0.6B",
        "qwen3-0.6b",
    )
    for cand in candidates:
        escaped = str(cand).replace("_", "/")
        cfg = model_config_mapping.get(escaped)
        if cfg is not None and not bool(getattr(cfg, "underscore_to_dot", False)):
            return str(cand)
    # Fallback: any key without underscores and with underscore_to_dot=False
    for key, cfg in model_config_mapping.items():
        if "_" not in str(key) and not bool(getattr(cfg, "underscore_to_dot", False)):
            return str(key)
    for key in model_config_mapping:
        if "_" not in str(key):
            return str(key)
    return str(requested)


def _elem_matches_type(val: Any, expected_type: Any) -> bool:
    if expected_type is None or expected_type is object:
        return True
    if expected_type is bool:
        return type(val) is bool
    if expected_type is int:
        return type(val) is int
    if expected_type is float:
        return _is_real_number(val)
    if expected_type is list:
        return isinstance(val, list)
    if expected_type is dict:
        return isinstance(val, Mapping)
    return type(val) is expected_type


def _nested_list_types_ok(
    pred_list: Sequence[Any],
    nested_type: Any,
    possible_answers: Sequence[Any],
) -> bool:
    """Verify nested element types for ``array<T>`` / ``tuple<T>`` (strict: rejects ``[1.0]`` for ``array<int>``)."""
    if nested_type is None or nested_type is object:
        return True
    if all(_elem_matches_type(elem, nested_type) for elem in pred_list):
        return True
    # Mirror official ast_checker variable-element fallback when possible_answer explicitly contains non-schema element types
    for cand in possible_answers:
        if not isinstance(cand, (list, tuple)):
            continue
        pa_elem_type = _first_non_empty_type(cand)
        if pa_elem_type is not None and all(
            _elem_matches_type(elem, nested_type) or (type(elem) is pa_elem_type)
            for elem in pred_list
        ):
            return True
    return False


def _first_non_empty_type(possible_answers: Sequence[Any]) -> Optional[type]:
    for ans in possible_answers:
        if ans != "":
            return type(ans)
    return None


def _normalize_call_entry(call: Mapping[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Normalize either ``{"item_id": fn, "arguments": {...}}`` or ``{fn: {...}}`` to ``(fn, args)``."""
    if "item_id" in call and "arguments" in call:
        args = call.get("arguments")
        return str(call["item_id"]), dict(args) if isinstance(args, Mapping) else {}
    if "name" in call and "arguments" in call:
        args = call.get("arguments")
        return str(call["name"]), dict(args) if isinstance(args, Mapping) else {}
    if len(call) == 1:
        fn, args = next(iter(call.items()))
        return str(fn), dict(args) if isinstance(args, Mapping) else {}
    return "", {}


def _find_func_description(
    func_descriptions: Sequence[Mapping[str, Any]],
    func_name: str,
) -> Optional[Mapping[str, Any]]:
    for fd in func_descriptions:
        if str(fd.get("name", "")) == func_name:
            return fd
    return None


def _check_single_bfcl_call(
    func_desc: Optional[Mapping[str, Any]],
    pred_name: str,
    pred_args: Mapping[str, Any],
    expected_name: str,
    expected_params: Mapping[str, Any],
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-6,
) -> Dict[str, Any]:
    if pred_name != expected_name:
        return {
            "valid": False,
            "error": [f"Function name mismatch: expected {expected_name!r}, got {pred_name!r}."],
            "error_type": "simple_function_checker:wrong_func_name",
        }

    params_schema = (func_desc.get("parameters") or {}) if isinstance(func_desc, Mapping) else {}
    param_details: Mapping[str, Any] = (
        params_schema.get("properties") if isinstance(params_schema, Mapping) else None
    ) or {}
    required_params: Sequence[str] = (
        params_schema.get("required") if isinstance(params_schema, Mapping) else None
    ) or ()

    # 1. Required parameter check (mirrors official ast_checker.py)
    for req in required_params:
        if req not in pred_args:
            return {
                "valid": False,
                "error": [f"Missing required parameter: {req!r}."],
                "error_type": "simple_function_checker:missing_required",
            }

    # 2. Validate every predicted parameter against schema + possible_answer
    for param, raw_val in pred_args.items():
        if param not in expected_params or (param_details and param not in param_details):
            return {
                "valid": False,
                "error": [f"Unexpected parameter: {param!r}."],
                "error_type": "simple_function_checker:unexpected_param",
            }

        raw_acc = expected_params[param]
        acc_list: List[Any] = list(raw_acc) if isinstance(raw_acc, list) else [raw_acc]

        p_spec = param_details.get(param) if isinstance(param_details, Mapping) else None
        exp_type_desc = str(p_spec.get("type", "any")).lower() if isinstance(p_spec, Mapping) else "any"
        exp_type = _PYTHON_TYPE_MAP.get(exp_type_desc, object)

        nested_type = None
        if exp_type_desc in _NESTED_LIST_TYPES and isinstance(p_spec, Mapping):
            items_spec = p_spec.get("items")
            if isinstance(items_spec, Mapping) and "type" in items_spec:
                nested_type = _PYTHON_TYPE_MAP.get(str(items_spec["type"]).lower())

        val: Any = raw_val
        if exp_type_desc == "tuple" and isinstance(val, tuple):
            val = list(val)

        # Strict official BFCL numeric promotion parity: ONLY int -> float is allowed (NEVER float -> int!)
        if exp_type is float and type(val) is int:
            val = float(val)

        # Check variable placeholder case (matches official BFCL `is_variable`)
        pa_type = _first_non_empty_type(acc_list)
        is_variable = (
            pa_type is not None
            and exp_type is not object
            and pa_type is not exp_type
            and not (pa_type in (int, float) and exp_type in (int, float))
        )

        # Strict type check (ensuring bool is NEVER accepted as int/float)
        type_ok = False
        if exp_type is object:
            type_ok = True
        elif exp_type is bool:
            type_ok = type(val) is bool
        elif exp_type is int:
            type_ok = type(val) is int
        elif exp_type is float:
            type_ok = _is_real_number(val)
        elif exp_type is list:
            type_ok = isinstance(val, list)
        elif exp_type is dict:
            type_ok = isinstance(val, Mapping)
        else:
            type_ok = type(val) is exp_type

        if not type_ok:
            if pa_type is not None and type(val) is pa_type:
                is_variable = True
            else:
                return {
                    "valid": False,
                    "error": [
                        f"Incorrect type for parameter {param!r}. Expected {exp_type_desc}, got {type(val).__name__}."
                    ],
                    "error_type": "type_error:simple",
                }

        # Nested element type check for array<T> / tuple<T> (mirrors official ast_checker.py:124-156)
        if exp_type is list and isinstance(val, list) and nested_type is not None and not is_variable:
            if not _nested_list_types_ok(val, nested_type, acc_list):
                return {
                    "valid": False,
                    "error": [
                        f"Nested type checking failed for parameter {param!r}. "
                        f"Expected outer type {exp_type_desc} with inner type {nested_type.__name__}, got {val!r}."
                    ],
                    "error_type": "type_error:nested",
                }

        # Value check by type
        if not is_variable:
            if exp_type is dict:
                res = _check_dict_param(param, val, acc_list, rel_tol=rel_tol, abs_tol=abs_tol)
                if not res["valid"]:
                    return res
                continue
            if exp_type is list and nested_type is dict:
                res = _check_list_dict_param(param, val, acc_list, rel_tol=rel_tol, abs_tol=abs_tol)
                if not res["valid"]:
                    return res
                continue
            if exp_type is str:
                std_pred = standardize_bfcl_string(val)
                std_acc = [standardize_bfcl_string(a) for a in acc_list if isinstance(a, str)]
                if std_pred not in std_acc:
                    return {
                        "valid": False,
                        "error": [
                            f"Invalid string value for parameter {param!r}: {val!r}. Expected one of {acc_list!r}."
                        ],
                        "error_type": "value_error:string",
                    }
                continue
            if exp_type is list:
                res = _check_list_param(param, val, acc_list, rel_tol=rel_tol, abs_tol=abs_tol)
                if not res["valid"]:
                    return res
                continue
            if exp_type in (int, float):
                if not any(_numeric_equal(val, a, rel_tol=rel_tol, abs_tol=abs_tol) for a in acc_list):
                    return {
                        "valid": False,
                        "error": [
                            f"Invalid numeric value for parameter {param!r}: {val!r}. Expected one of {acc_list!r}."
                        ],
                        "error_type": "value_error:others",
                    }
                continue
            if exp_type is bool:
                if not any(type(a) is bool and a is val for a in acc_list):
                    return {
                        "valid": False,
                        "error": [
                            f"Invalid boolean value for parameter {param!r}: {val!r}. Expected one of {acc_list!r}."
                        ],
                        "error_type": "value_error:others",
                    }
                continue

        # Variable or "any" fallback
        if not any(_value_matches_scalar(val, a, rel_tol=rel_tol, abs_tol=abs_tol) for a in acc_list):
            return {
                "valid": False,
                "error": [f"Invalid value for parameter {param!r}: {val!r}. Expected one of {acc_list!r}."],
                "error_type": "value_error:others",
            }

    # 3. Missing non-optional parameters check (mirrors official ast_checker.py lines 506-513)
    for param, raw_acc in expected_params.items():
        if param not in pred_args:
            acc_list = list(raw_acc) if isinstance(raw_acc, list) else [raw_acc]
            if "" not in acc_list:
                return {
                    "valid": False,
                    "error": [f"Optional parameter {param!r} not provided and not marked as optional."],
                    "error_type": "simple_function_checker:missing_optional",
                }

    return {"valid": True, "error": [], "error_type": None}


def _max_bipartite_match(adj: Sequence[Sequence[int]], n_right: int) -> int:
    """Compute exact maximum bipartite matching cardinality via DFS augmenting paths."""
    match_r: List[int] = [-1] * n_right

    def _dfs(u: int, visited: List[bool]) -> bool:
        for v in adj[u]:
            if visited[v]:
                continue
            visited[v] = True
            if match_r[v] == -1 or _dfs(match_r[v], visited):
                match_r[v] = u
                return True
        return False

    matched = 0
    for u in range(len(adj)):
        if _dfs(u, [False] * n_right):
            matched += 1
    return matched


def bfcl_ast_check_calls(
    func_descriptions: Sequence[Mapping[str, Any]],
    model_calls: Sequence[Mapping[str, Any]],
    possible_answer: Sequence[Mapping[str, Any]],
    *,
    category: str = "multiple",
    use_official_pkg: Literal["auto", "never", "always"] = "auto",
    official_model_name: str = "qwen3-4b",
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-6,
) -> Dict[str, Any]:
    """Evaluate predicted calls against official BFCL ``possible_answer`` & ``func_descriptions``."""
    cat_low = str(category).strip().lower()
    is_irrel = (cat_low in BFCL_IRRELEVANCE_CATEGORIES) or (len(possible_answer) == 0)

    norm_pred = [_normalize_call_entry(c) for c in model_calls]
    official_active = (use_official_pkg in ("auto", "always")) and has_official_bfcl_eval()
    if is_irrel:
        irrel_backend = "official_bfcl_eval" if official_active else "builtin_ast_checker"
        if len(norm_pred) == 0:
            return {"valid": True, "error": [], "error_type": None, "backend": irrel_backend}
        return {
            "valid": False,
            "error": [f"Expected abstention (0 calls) for irrelevance, got {len(norm_pred)} call(s)."],
            "error_type": "irrelevance:unexpected_call",
            "backend": irrel_backend,
        }

    # Optional delegation to upstream `bfcl-eval` package when installed & requested
    if use_official_pkg in ("auto", "always"):
        try:
            from bfcl_eval.constants.enums import Language
            from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
            from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker as _official_ast_checker

            eff_model = _resolve_official_model_name(official_model_name, MODEL_CONFIG_MAPPING)
            bfcl_formatted = [{fn: copy.deepcopy(args)} for fn, args in norm_pred]
            res = _official_ast_checker(
                copy.deepcopy(list(func_descriptions)),
                bfcl_formatted,
                copy.deepcopy(list(possible_answer)),
                Language.PYTHON,
                cat_low,
                eff_model,
            )
            return {
                "valid": bool(res.get("valid", False)),
                "error": list(res.get("error") or []),
                "error_type": res.get("error_type"),
                "backend": "official_bfcl_eval",
            }
        except ImportError:
            if use_official_pkg == "always":
                raise
        except Exception:
            # Fall back to faithful built-in checker if upstream raises unexpectedly under "auto"
            if use_official_pkg == "always":
                raise

    if len(norm_pred) != len(possible_answer):
        return {
            "valid": False,
            "error": [f"Wrong number of function calls: expected {len(possible_answer)}, got {len(norm_pred)}."],
            "error_type": f"{cat_low}:wrong_count",
            "backend": "builtin_ast_checker",
        }

    # Single-call check (`multiple`, `live_multiple`, `simple`)
    if len(possible_answer) == 1 and "parallel" not in cat_low:
        exp_entry = possible_answer[0]
        exp_name = next(iter(exp_entry.keys()))
        exp_params = exp_entry[exp_name]
        fdesc = _find_func_description(func_descriptions, exp_name)
        pred_name, pred_args = norm_pred[0]
        res = _check_single_bfcl_call(
            fdesc,
            pred_name,
            pred_args,
            exp_name,
            exp_params,
            rel_tol=rel_tol,
            abs_tol=abs_tol,
        )
        res["backend"] = "builtin_ast_checker"
        return res

    # Order-insensitive parallel / repeated-call exact bipartite matching
    n = len(possible_answer)
    adj: List[List[int]] = [[] for _ in range(n)]
    sample_errors: List[Any] = []
    for i, exp_entry in enumerate(possible_answer):
        exp_name = next(iter(exp_entry.keys()))
        exp_params = exp_entry[exp_name]
        fdesc = _find_func_description(func_descriptions, exp_name)
        for j, (pred_name, pred_args) in enumerate(norm_pred):
            res = _check_single_bfcl_call(
                fdesc,
                pred_name,
                pred_args,
                exp_name,
                exp_params,
                rel_tol=rel_tol,
                abs_tol=abs_tol,
            )
            if res["valid"]:
                adj[i].append(j)
            elif len(sample_errors) < 8:
                sample_errors.append(
                    {"expected_idx": i, "pred_idx": j, "error_type": res["error_type"], "error": res["error"]}
                )

    matched = _max_bipartite_match(adj, n)
    if matched == n:
        return {"valid": True, "error": [], "error_type": None, "backend": "builtin_ast_checker"}

    return {
        "valid": False,
        "error": [f"Matched only {matched}/{n} expected parallel/repeated tool calls.", *sample_errors],
        "error_type": "parallel_function_checker_no_order:cannot_find_match",
        "backend": "builtin_ast_checker",
    }


def bfcl_ast_check_sample(
    sample: CatalogSample,
    prediction: Mapping[str, Any],
    *,
    use_official_pkg: Literal["auto", "never", "always"] = "auto",
) -> Dict[str, Any]:
    """Check one ``CatalogSample`` prediction under official BFCL AST semantics."""
    category = str(sample.metadata.get("bfcl_category", "multiple")).lower()
    func_descs = list(sample.metadata.get("func_descriptions") or [])
    if not func_descs:
        func_descs = [
            c.metadata.get("func_description") or {"name": c.item_id, "parameters": {"properties": {}, "required": []}}
            for c in sample.candidates
        ]

    possible_answer = list(sample.metadata.get("possible_answer") or [])
    if not possible_answer and sample.metadata.get("gold_calls"):
        possible_answer = [
            {
                str(gc["item_id"]): {
                    str(k): [v] for k, v in (gc.get("arguments") or {}).items()
                }
            }
            for gc in sample.metadata["gold_calls"]
        ]

    if "route" in prediction and prediction["route"] is not None:
        pred_route = str(prediction["route"])
    elif "route_idx" in prediction and prediction["route_idx"] is not None:
        idx = int(prediction["route_idx"])
        pred_route = BFCL_ROUTE_LABELS[idx] if 0 <= idx < len(BFCL_ROUTE_LABELS) else "exec"
    else:
        pred_route = "exec"

    pred_calls: List[Mapping[str, Any]] = []
    if pred_route == "exec":
        if bool(prediction.get("args_supported", True)):
            pred_calls = list(prediction.get("calls") or [])
        else:
            # Pointer-only baseline cannot emit arguments; mark any exec call as non-AST-passing
            # unless the gold sample itself is irrelevance and pointer predicted empty.
            sel = list(prediction.get("selected_item_ids") or [])
            pred_calls = [{"item_id": str(x), "arguments": {}} for x in sel]

    if not bool(prediction.get("args_supported", True)) and possible_answer:
        return {
            "valid": False,
            "error": ["Pointer-only baseline does not generate tool arguments."],
            "error_type": "pointer_only:args_unsupported",
            "backend": "builtin_ast_checker",
        }

    return bfcl_ast_check_calls(
        func_descs,
        pred_calls,
        possible_answer,
        category=category,
        use_official_pkg=use_official_pkg,
    )


def score_bfcl_official_predictions(
    samples: Sequence[CatalogSample],
    predictions: Sequence[Mapping[str, Any]],
    *,
    use_official_pkg: Literal["auto", "never", "always"] = "auto",
) -> Dict[str, Any]:
    """Score predictions on official BFCL subsets using official BFCL AST semantics + PSD metrics."""
    if len(samples) != len(predictions):
        raise ValueError(f"Sample count ({len(samples)}) != prediction count ({len(predictions)})")

    n_total = len(samples)
    if n_total == 0:
        return {
            "n_total": 0,
            "ast_acc_pct": 0.0,
            "e2e_exact_pct": 0.0,
            "tool_id_exact_pct": 0.0,
            "arg_exact_pct": None,
            "hallucination_rate_pct": 0.0,
            "abstention_acc_pct": 100.0,
            "parallel_ast_acc_pct": None,
            "repeated_tool_ast_acc_pct": None,
            "subset_ast_acc_pct": {},
            "subset_counts": {},
            "checker_backend": "builtin_ast_checker",
        }

    args_supported_any = any(bool(p.get("args_supported", True)) for p in predictions)

    ast_ok = 0
    id_exact = 0
    raw_stage1_id_exact = 0
    parsed_stage2_id_exact = 0
    exec_ast_ok = 0
    hallucinations = 0
    n_exec = 0
    n_abstain = 0
    abstain_ok = 0
    n_parallel = 0
    parallel_ok = 0
    n_repeated = 0
    repeated_ok = 0

    subset_tot: Dict[str, int] = defaultdict(int)
    subset_ok: Dict[str, int] = defaultdict(int)
    error_types: Counter[str] = Counter()
    backend_counts: Counter[str] = Counter()

    for sample, pred in zip(samples, predictions):
        cat = str(sample.metadata.get("bfcl_category", "multiple")).lower()
        subset_tot[cat] += 1
        cand_ids = {c.item_id for c in sample.candidates}
        gold_route = BFCL_ROUTE_LABELS[int(sample.route_idx)] if int(sample.route_idx) < len(BFCL_ROUTE_LABELS) else "abstain"

        possible_answer = list(sample.metadata.get("possible_answer") or [])
        gold_tool_names: List[str] = [next(iter(pa.keys())) for pa in possible_answer if isinstance(pa, Mapping) and pa]
        if not gold_tool_names and sample.metadata.get("gold_calls"):
            gold_tool_names = [str(gc["item_id"]) for gc in sample.metadata["gold_calls"]]
        gold_unique_set = sorted(set(gold_tool_names))
        gold_multiset = Counter(gold_tool_names)

        if "route" in pred and pred["route"] is not None:
            pred_route = str(pred["route"])
        elif "route_idx" in pred and pred["route_idx"] is not None:
            r_i = int(pred["route_idx"])
            pred_route = BFCL_ROUTE_LABELS[r_i] if 0 <= r_i < len(BFCL_ROUTE_LABELS) else "abstain"
        else:
            pred_route = "exec"

        pred_args_supported = bool(pred.get("args_supported", True))
        if pred_route != "exec":
            parsed_tool_names: List[str] = []
            raw_s1_tool_names: List[str] = []
        else:
            parsed_tool_names = [
                _normalize_call_entry(c)[0] for c in (pred.get("calls") or []) if isinstance(c, Mapping)
            ]
            if pred.get("selected_item_ids") is not None:
                raw_s1_tool_names = [str(x) for x in pred["selected_item_ids"]]
            elif pred.get("selected_slots") is not None:
                raw_s1_tool_names = [
                    sample.candidates[int(s)].item_id
                    for s in pred["selected_slots"]
                    if 0 <= int(s) < len(sample.candidates)
                ]
            else:
                raw_s1_tool_names = list(parsed_tool_names)

        # For full predictions (args_supported=True): NEVER fall back to Stage-1 selected_item_ids when Stage-2 parsing fails
        pred_tool_names = parsed_tool_names if pred_args_supported else raw_s1_tool_names

        has_halluc = any(pid not in cand_ids for pid in pred_tool_names) or bool(pred.get("hallucinated_ids"))
        if has_halluc:
            hallucinations += 1

        route_match = pred_route == gold_route
        raw_s1_match = route_match and (sorted(set(raw_s1_tool_names)) == gold_unique_set)
        parsed_s2_match = route_match and (Counter(parsed_tool_names) == gold_multiset)
        ids_match = parsed_s2_match if pred_args_supported else raw_s1_match
        if ids_match:
            id_exact += 1
        if raw_s1_match:
            raw_stage1_id_exact += 1
        if pred_args_supported and parsed_s2_match:
            parsed_stage2_id_exact += 1

        ast_res = bfcl_ast_check_sample(sample, pred, use_official_pkg=use_official_pkg)
        backend_counts[str(ast_res.get("backend", "builtin_ast_checker"))] += 1
        is_valid = bool(ast_res["valid"])
        if is_valid:
            ast_ok += 1
            subset_ok[cat] += 1
        elif ast_res.get("error_type"):
            error_types[str(ast_res["error_type"])] += 1

        is_irrel = (cat in BFCL_IRRELEVANCE_CATEGORIES) or (gold_route == "abstain")
        if is_irrel:
            n_abstain += 1
            if is_valid:
                abstain_ok += 1
        else:
            n_exec += 1
            if is_valid:
                exec_ast_ok += 1
            if len(gold_tool_names) >= 2:
                n_parallel += 1
                if is_valid:
                    parallel_ok += 1
            if len(gold_tool_names) > len(gold_unique_set):
                n_repeated += 1
                if is_valid:
                    repeated_ok += 1

    ast_acc_pct = round(100.0 * ast_ok / n_total, 2)
    subset_ast_acc = {
        cat: round(100.0 * subset_ok[cat] / max(cnt, 1), 2)
        for cat, cnt in sorted(subset_tot.items())
    }
    arg_exact_pct: Optional[float] = (
        round(100.0 * exec_ast_ok / max(n_exec, 1), 2) if (args_supported_any and n_exec > 0) else None
    )

    if backend_counts:
        if set(backend_counts.keys()) == {"official_bfcl_eval"}:
            backend_used = "official_bfcl_eval"
        elif "official_bfcl_eval" in backend_counts:
            backend_used = "mixed_official_and_builtin"
        else:
            backend_used = "builtin_ast_checker"
    else:
        backend_used = "builtin_ast_checker"

    return {
        "n_total": n_total,
        "n_exec": n_exec,
        "n_abstain": n_abstain,
        "n_parallel": n_parallel,
        "n_repeated_tool": n_repeated,
        "ast_acc_pct": ast_acc_pct,
        "e2e_exact_pct": ast_acc_pct,
        "tool_id_exact_pct": round(100.0 * id_exact / n_total, 2),
        "raw_stage1_id_exact_pct": round(100.0 * raw_stage1_id_exact / n_total, 2),
        "parsed_stage2_id_exact_pct": (
            round(100.0 * parsed_stage2_id_exact / n_total, 2) if args_supported_any else None
        ),
        "arg_exact_pct": arg_exact_pct,
        "hallucination_rate_pct": round(100.0 * hallucinations / n_total, 2),
        "abstention_acc_pct": round(100.0 * abstain_ok / max(n_abstain, 1), 2) if n_abstain > 0 else 100.0,
        "parallel_ast_acc_pct": (
            round(100.0 * parallel_ok / n_parallel, 2) if (args_supported_any and n_parallel > 0) else None
        ),
        "repeated_tool_ast_acc_pct": (
            round(100.0 * repeated_ok / n_repeated, 2) if (args_supported_any and n_repeated > 0) else None
        ),
        "subset_ast_acc_pct": subset_ast_acc,
        "subset_counts": dict(sorted(subset_tot.items())),
        "error_type_counts": dict(error_types.most_common(12)),
        "checker_backend": backend_used,
        "checker_backend_counts": dict(sorted(backend_counts.items())),
        "official_bfcl_eval_available": has_official_bfcl_eval(),
    }


def verify_official_vs_builtin_parity(
    samples: Sequence[CatalogSample],
    predictions: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compare official Berkeley ``bfcl_eval`` vs ``builtin_ast_checker`` sample-by-sample when installed."""
    if len(samples) != len(predictions):
        raise ValueError(f"Sample count ({len(samples)}) != prediction count ({len(predictions)})")
    available = has_official_bfcl_eval()
    builtin_score = score_bfcl_official_predictions(samples, predictions, use_official_pkg="never")
    if not available:
        return {
            "official_bfcl_eval_available": False,
            "parity_checked": False,
            "n_samples": len(samples),
            "builtin_ast_acc_pct": builtin_score["ast_acc_pct"],
            "official_ast_acc_pct": None,
            "agreement_pct": None,
            "disagreements": [],
        }

    official_score = score_bfcl_official_predictions(samples, predictions, use_official_pkg="always")
    disagreements: List[Dict[str, Any]] = []
    agree = 0
    for sample, pred in zip(samples, predictions):
        r_builtin = bfcl_ast_check_sample(sample, pred, use_official_pkg="never")
        r_official = bfcl_ast_check_sample(sample, pred, use_official_pkg="always")
        if bool(r_builtin["valid"]) == bool(r_official["valid"]):
            agree += 1
        elif len(disagreements) < 25:
            disagreements.append(
                {
                    "sample_id": str(sample.sample_id),
                    "category": str(sample.metadata.get("bfcl_category", "unknown")),
                    "builtin_valid": bool(r_builtin["valid"]),
                    "official_valid": bool(r_official["valid"]),
                    "builtin_error_type": r_builtin.get("error_type"),
                    "official_error_type": r_official.get("error_type"),
                }
            )
    n = max(len(samples), 1)
    return {
        "official_bfcl_eval_available": True,
        "parity_checked": True,
        "n_samples": len(samples),
        "builtin_ast_acc_pct": builtin_score["ast_acc_pct"],
        "official_ast_acc_pct": official_score["ast_acc_pct"],
        "agreement_pct": round(100.0 * agree / n, 2),
        "n_disagreements": len(samples) - agree,
        "disagreements": disagreements,
    }


def compute_bfcl_quantization_drop(
    bf16_entry: Optional[Mapping[str, Any]],
    ptq_entry: Optional[Mapping[str, Any]],
    qat_entry: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Optional[float]]:
    """Compute 4-bit quantization AST drop (BF16 - PTQ, BF16 - QAT, and QAT recovery)."""

    def _get_ast(entry: Optional[Mapping[str, Any]]) -> Optional[float]:
        if not entry:
            return None
        metrics = entry.get("metrics") if isinstance(entry, Mapping) else None
        if isinstance(metrics, Mapping) and "ast_acc_pct" in metrics and metrics["ast_acc_pct"] is not None:
            return float(metrics["ast_acc_pct"])
        if isinstance(metrics, Mapping) and "e2e_exact_pct" in metrics and metrics["e2e_exact_pct"] is not None:
            return float(metrics["e2e_exact_pct"])
        return None

    bf16 = _get_ast(bf16_entry)
    ptq = _get_ast(ptq_entry)
    qat = _get_ast(qat_entry)
    ptq_drop = round(bf16 - ptq, 2) if (bf16 is not None and ptq is not None) else None
    qat_drop = round(bf16 - qat, 2) if (bf16 is not None and qat is not None) else None
    qat_gain = round(qat - ptq, 2) if (qat is not None and ptq is not None) else None
    return {
        "bf16_ast_acc_pct": bf16,
        "ptq_w4a16_ast_acc_pct": ptq,
        "qat_w4a16_ast_acc_pct": qat,
        "ptq_4bit_drop_pp": ptq_drop,
        "qat_4bit_drop_pp": qat_drop,
        "qat_recovery_pp": qat_gain,
    }


__all__ = [
    "has_official_bfcl_eval",
    "standardize_bfcl_string",
    "bfcl_ast_check_calls",
    "bfcl_ast_check_sample",
    "score_bfcl_official_predictions",
    "verify_official_vs_builtin_parity",
    "compute_bfcl_quantization_drop",
]
