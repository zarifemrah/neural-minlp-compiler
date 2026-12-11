"""SymPy symbolic computational graph & bilinear/multilinear coupling analyzer (Section 3.2)."""

from __future__ import annotations

from dataclasses import dataclass, field
import sympy as sp


@dataclass(frozen=True)
class LinearTerm:
    """Affine term coeff * var_name."""

    var_name: str
    coeff: float


@dataclass(frozen=True)
class BilinearCoupling:
    """Bilinear product coeff * v_name * y_name linking decision var v and surrogate output y."""

    v_name: str
    y_name: str
    coeff: float
    coupling_type: str  # "glover_discrete" | "lifted_quad_cdmr" | "sparse_cdmr" | "mccormick"
    v_input_idx: int | None = None
    y_output_idx: int | None = None


@dataclass(frozen=True)
class MultilinearStep:
    """One binary multiplication node aux_name = left * right in a Recursive McCormick DAG."""

    aux_name: str
    left: str
    right: str


@dataclass
class SymbolicCompilationPlan:
    """Verified symbolic decomposition of an objective or constraint expression."""

    original_expr: sp.Expr
    constant: float = 0.0
    linear_terms: list[LinearTerm] = field(default_factory=list)
    bilinear_couplings: list[BilinearCoupling] = field(default_factory=list)
    rml_steps: list[MultilinearStep] = field(default_factory=list)
    rml_top_coeffs: list[LinearTerm] = field(default_factory=list)
    verified_equivalent: bool = False


def analyze_symbolic_expression(
    expr: sp.Expr,
    input_var_names: list[str],
    output_var_names: list[str],
    discrete_var_names: set[str] | None = None,
    sense: str = "minimize",
    own_slopes: dict[tuple[str, str], float] | None = None,
) -> SymbolicCompilationPlan:
    """Parse a SymPy polynomial expression over (v, y) and route every coupling term.

    Automatically:
      1. Expands `expr` into canonical additive monomials.
      2. Classifies constants, linear terms, bilinear v*y couplings, and higher-order
         multilinear terms (decomposed into a Recursive McCormick DAG).
      3. Routes each bilinear v*y coupling to the tightest valid convexification:
           - 'glover_discrete'  if v is in `discrete_var_names`
           - 'lifted_quad_cdmr' if v is a network input with favorable curvature sign
                                (alpha > 0 for minimize with coeff > 0, or alpha < 0 for maximize with coeff > 0)
           - 'sparse_cdmr'      if v is continuous and coupled to a ReLU output y
      4. Proves exact algebraic equivalence of the decomposed DAG against `expr` via SymPy.
    """
    discrete_set = discrete_var_names or set()
    slopes = own_slopes or {}
    in_map = {name: idx for idx, name in enumerate(input_var_names)}
    out_map = {name: idx for idx, name in enumerate(output_var_names)}

    expanded = sp.expand(expr)
    terms = sp.Add.make_args(expanded)

    plan = SymbolicCompilationPlan(original_expr=expr)
    rml_counter = 0
    rml_cache: dict[tuple[str, str], str] = {}
    rml_sym_defs: dict[str, sp.Expr] = {}

    for term in terms:
        coeff_sym, rest = term.as_coeff_Mul()
        coeff = float(coeff_sym)
        if abs(coeff) < 1e-15:
            continue

        if rest == 1:
            plan.constant += coeff
            continue

        # Extract variable factors with multiplicity
        factors: list[str] = []
        for f in sp.Mul.make_args(rest):
            if isinstance(f, sp.Pow):
                base, exp = f.as_base_exp()
                assert isinstance(base, sp.Symbol) and exp.is_Integer and int(exp) >= 1, (
                    f"Unsupported non-polynomial factor: {f}"
                )
                factors.extend([str(base)] * int(exp))
            elif isinstance(f, sp.Symbol):
                factors.append(str(f))
            else:
                raise ValueError(f"Unsupported symbolic factor in term {term}: {f}")

        if len(factors) == 1:
            plan.linear_terms.append(LinearTerm(var_name=factors[0], coeff=coeff))
            continue

        if len(factors) == 2:
            a, b = factors
            # Check if one is a decision/input var and the other is a neural output var
            if a in out_map and b not in out_map:
                a, b = b, a
            if b in out_map and a not in out_map:
                v_name, y_name = a, b
                v_idx = in_map.get(v_name)
                y_idx = out_map[y_name]

                if v_name in discrete_set:
                    ctype = "glover_discrete"
                elif v_idx is not None and (v_name, y_name) in slopes:
                    alpha = slopes[(v_name, y_name)]
                    # Favorable curvature for zero-binary lower tangent cuts on q = v^2:
                    # minimize +(coeff * alpha) * v^2 => needs coeff * alpha > 0
                    # maximize +(coeff * alpha) * v^2 => needs coeff * alpha < 0
                    eff_curv = coeff * alpha
                    favorable = (sense == "minimize" and eff_curv > 1e-9) or (
                        sense == "maximize" and eff_curv < -1e-9
                    )
                    ctype = "lifted_quad_cdmr" if favorable else "sparse_cdmr"
                else:
                    ctype = "sparse_cdmr"

                plan.bilinear_couplings.append(
                    BilinearCoupling(
                        v_name=v_name,
                        y_name=y_name,
                        coeff=coeff,
                        coupling_type=ctype,
                        v_input_idx=v_idx,
                        y_output_idx=y_idx,
                    )
                )
                continue

        # Higher-order multilinear term (or v*v / y*y): Recursive McCormick association tree
        # Sort factors deterministically so shared sub-products are deduplicated in the DAG!
        cur_factors = sorted(factors)
        while len(cur_factors) > 1:
            left = cur_factors.pop(0)
            right = cur_factors.pop(0)
            pair = (left, right) if left <= right else (right, left)
            if pair in rml_cache:
                aux = rml_cache[pair]
            else:
                aux = f"__rml_{rml_counter}"
                rml_counter += 1
                rml_cache[pair] = aux
                plan.rml_steps.append(MultilinearStep(aux_name=aux, left=pair[0], right=pair[1]))
                left_expr = rml_sym_defs.get(pair[0], sp.Symbol(pair[0]))
                right_expr = rml_sym_defs.get(pair[1], sp.Symbol(pair[1]))
                rml_sym_defs[aux] = left_expr * right_expr
            cur_factors.insert(0, aux)
        plan.rml_top_coeffs.append(LinearTerm(var_name=cur_factors[0], coeff=coeff))

    # Algebraic equivalence check via SymPy
    reconstructed = sp.Float(plan.constant)
    for lt in plan.linear_terms:
        reconstructed += sp.Float(lt.coeff) * sp.Symbol(lt.var_name)
    for bc in plan.bilinear_couplings:
        reconstructed += sp.Float(bc.coeff) * sp.Symbol(bc.v_name) * sp.Symbol(bc.y_name)
    for rt in plan.rml_top_coeffs:
        reconstructed += sp.Float(rt.coeff) * rml_sym_defs[rt.var_name]

    diff = sp.expand(reconstructed - expanded)
    # Check all residual coefficients are numerically zero
    max_resid = 0.0
    for arg in sp.Add.make_args(diff):
        c, _ = arg.as_coeff_Mul()
        max_resid = max(max_resid, abs(float(c)))
    plan.verified_equivalent = max_resid < 1e-10
    assert plan.verified_equivalent, f"Symbolic decomposition failed equivalence check: max_resid={max_resid}"
    return plan
