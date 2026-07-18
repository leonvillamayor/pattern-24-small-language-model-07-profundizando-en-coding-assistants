"""
Pattern 24 — Ep.7: Métrica de calidad funcional para Coding Assistants SLM.

Por qué BLEU no basta en código:
  - BLEU mide n-gramas textuales → "def add(a, b): return a+b" y
    "def add(b, a): return b+a" son idénticos para BLEU pero no
    semánticamente equivalentes en todos los contextos.
  - Una completion puede tener BLEU altísimo y aun así no compilar
    (imports alucinados, sintaxis rota, indentación Python inválida).
  - En un editor donde el dev escribe 8h/día, una alucinación de
    sintaxis se paga en minutos de debug, no en UX.

Métricas duras que sí cuentan:
  1. AST Structural Match  → ¿la forma sintáctica es la esperada?
  2. Test Pass Rate        → ¿se comporta como dice el docstring/test?
  3. CodeBLEU              → BLEU ponderado por n-gramas sintácticos
                             y de flujo de datos.
  4. Hallucination Rate    → símbolos inventados (imports/funciones
                             que no existen en el repo).
"""

from __future__ import annotations

import ast
import math
import re
import subprocess
import sys
import tempfile
import textwrap
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


# ---------------------------------------------------------------------------
# 1. Métrica: AST Structural Match
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AstSignature:
    """Huella estructural de una función: nombre, args, número de returns."""

    name: str
    arg_names: tuple[str, ...]
    return_count: int
    raises: tuple[str, ...]

    @classmethod
    def from_source(cls, source: str) -> AstSignature:
        tree = ast.parse(source)
        fn = next(
            (n for n in tree.body if isinstance(n, ast.FunctionDef)),
            None,
        )
        if fn is None:
            raise ValueError("No se encontró una función top-level.")
        return cls(
            name=fn.name,
            arg_names=tuple(a.arg for a in fn.args.args),
            return_count=sum(isinstance(n, ast.Return) for n in ast.walk(fn)),
            raises=tuple(
                ast.unparse(e) for n in ast.walk(fn)
                if isinstance(n, ast.Raise) and n.exc is not None
                for e in [n.exc]
            ),
        )

    def exact_match(self, other: AstSignature) -> float:
        """Exact-match por campo (Checks del ep.6: Args/Returns/Raises)."""
        score = 0.0
        score += 0.30 if self.name == other.name else 0.0
        score += 0.30 if self.arg_names == other.arg_names else 0.0
        score += 0.20 if self.return_count == other.return_count else 0.0
        score += 0.20 if set(self.raises) == set(other.raises) else 0.0
        return score


# ---------------------------------------------------------------------------
# 2. Métrica: Test Pass Rate (corrección funcional real)
# ---------------------------------------------------------------------------
@dataclass
class TestHarness:
    """Ejecuta tests aislados en un subprocess y mide pass rate."""

    timeout_s: float = 5.0

    def run(self, candidate: str, reference: str) -> float:
        """0.0 (falla todo) — 1.0 (pasan todos los asserts)."""
        program = textwrap.dedent(f"""
            {reference}      # contiene asserts
            {candidate}      # completion del SLM
        """)
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "eval.py"
            script.write_text(program, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, str(script)],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                    check=False,
                )
                if proc.returncode != 0:
                    return 0.0
                return 1.0  # sin excepción → todos los asserts pasaron
            except subprocess.TimeoutExpired:
                return 0.0  # bucle infinito = falla


# ---------------------------------------------------------------------------
# 3. Métrica: CodeBLEU simplificado (BLEU + bonus sintáctico)
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|[^\sA-Za-z_0-9]")


def _tokenize(src: str) -> list[str]:
    return _TOKEN_RE.findall(src)


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def code_bleu(candidate: str, reference: str, max_n: int = 4) -> float:
    """BLEU con suavizado + bonus por coincidencia de keywords Python."""
    cand_t, ref_t = _tokenize(candidate), _tokenize(reference)
    if not cand_t or not ref_t:
        return 0.0

    # BLEU clásico (precisión geométrica de n-gramas)
    log_prec = 0.0
    for n in range(1, max_n + 1):
        c_ng, r_ng = _ngrams(cand_t, n), _ngrams(ref_t, n)
        overlap = sum((c_ng & r_ng).values())
        precision = (overlap + 1.0) / (sum(c_ng.values()) + 1.0)
        log_prec += math.log(precision)
    bleu = math.exp(log_prec / max_n)

    # Bonus sintáctico: nodos AST que coinciden
    try:
        cand_nodes = Counter(
            type(n).__name__ for n in ast.walk(ast.parse(candidate))
        )
        ref_nodes = Counter(
            type(n).__name__ for n in ast.walk(ast.parse(reference))
        )
        ast_overlap = sum((cand_nodes & ref_nodes).values())
        ast_bonus = ast_overlap / max(sum(ref_nodes.values()), 1)
    except SyntaxError:
        return 0.0  # sintaxis rota → CodeBLEU = 0

    return 0.7 * bleu + 0.3 * ast_bonus


# ---------------------------------------------------------------------------
# 4. Métrica: Hallucination Rate (símbolos que no existen en el repo)
# ---------------------------------------------------------------------------
@dataclass
class HallucinationDetector:
    repo_symbols: set[str] = field(default_factory=set)

    def from_repo(self, repo_root: Path) -> HallucinationDetector:
        syms: set[str] = set()
        for py in repo_root.rglob("*.py"):
            try:
                tree = ast.parse(py.read_text(encoding="utf-8"))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    syms.add(node.name)
        self.repo_symbols = syms
        return self

    def rate(self, candidate: str) -> float:
        """Fracción de identificadores en candidate que NO están en el repo."""
        try:
            tree = ast.parse(candidate)
        except SyntaxError:
            return 1.0  # sintaxis rota = alucinación total
        defined_here = {
            n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
        }
        used = {
            n.id for n in ast.walk(tree)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        } | {
            n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
        }
        external = used - defined_here - {
            "self", "cls", "args", "kwargs", "True", "False", "None",
            "print", "len", "range", "list", "dict", "set", "int",
            "str", "float", "isinstance", "type", "open", "Exception",
        }
        unknown = external - self.repo_symbols
        return len(unknown) / max(len(external), 1)


# ---------------------------------------------------------------------------
# 5. Gate de release (regla 3-de-5 del checklist del ep.6)
# ---------------------------------------------------------------------------
@dataclass
class QualityReport:
    exact_match: float
    test_pass_rate: float
    code_bleu: float
    hallucination_rate: float
    ast_compiles: bool

    def passes_gate(
        self,
        *,
        exact_match_min: float = 0.60,
        code_bleu_min: float = 0.45,
        test_pass_min: float = 0.80,
        hallucination_max: float = 0.10,
    ) -> bool:
        """
        Regla 3-de-5 + umbrales duros:
          exact_match >= 0.60 AND code_bleu >= 0.45
          AND ≥3 de 5 checks individuales pasan.
        """
        checks = {
            "ast_compiles": self.ast_compiles,
            "exact_match": self.exact_match >= exact_match_min,
            "test_pass_rate": self.test_pass_rate >= test_pass_min,
            "code_bleu": self.code_bleu >= code_bleu_min,
            "low_hallucination": self.hallucination_rate <= hallucination_max,
        }
        return (
            checks["exact_match"]
            and checks["code_bleu"]
            and sum(checks.values()) >= 3
        )


# ---------------------------------------------------------------------------
# 6. Orquestador: una llamada → un QualityReport
# ---------------------------------------------------------------------------
def evaluate_completion(
    candidate: str,
    reference: str,
    *,
    repo_root: Path | None = None,
) -> QualityReport:
    """Evalúa una completion del coding-assistant SLM contra su referencia."""
    # AST structural match
    try:
        cand_sig = AstSignature.from_source(candidate)
        ref_sig = AstSignature.from_source(reference)
        exact_match = cand_sig.exact_match(ref_sig)
        compiles = True
    except (ValueError, SyntaxError):
        exact_match, compiles = 0.0, False

    # Tests funcionales
    test_pass = TestHarness().run(candidate, reference) if compiles else 0.0

    # CodeBLEU
    bleu = code_bleu(candidate, reference) if compiles else 0.0

    # Alucinaciones (opcional: requiere repo)
    detector = HallucinationDetector()
    if repo_root is not None:
        detector.from_repo(repo_root)
    hallucination = detector.rate(candidate) if compiles else 1.0

    return QualityReport(
        exact_match=exact_match,
        test_pass_rate=test_pass,
        code_bleu=bleu,
        hallucination_rate=hallucination,
        ast_compiles=compiles,
    )


# ---------------------------------------------------------------------------
# 7. Demo: SLM candidato vs. teacher 12B vs. referencia ground-truth
# ---------------------------------------------------------------------------
def _ship_or_rollback(report: QualityReport, label: str) -> None:
    if report.passes_gate():
        print(f"  ✅ {label}: SHIP_SLM()")
    else:
        print(f"  ❌ {label}: ROLLBACK_TO_TEACHER()")


REFERENCE = '''
def divide(a: float, b: float) -> float:
    """Divide a entre b. Lanza ValueError si b == 0."""
    if b == 0:
        raise ValueError("divisor cero")
    return a / b
'''

GOOD_CANDIDATE = '''
def divide(a: float, b: float) -> float:
    if b == 0:
        raise ValueError("divisor cero")
    return a / b
'''

BAD_CANDIDATE = '''
def divide(a, c):  # arg name wrong → no calza con docstring/test
    if c == 0:
        raise Exception("fail")  # wrong exception type
    return a + c  # semánticamente incorrecto
'''

HALLUCINATED_CANDIDATE = '''
from utils import super_helper   # import que no existe
def divide(a, b):
    return super_helper(a, b)    # símbolo inventado
'''

if __name__ == "__main__":
    cases: Iterable[tuple[str, str]] = [
        ("good_candidate", GOOD_CANDIDATE),
        ("bad_candidate", BAD_CANDIDATE),
        ("hallucinated", HALLUCINATED_CANDIDATE),
    ]

    print("\n=== Ep.7 — Métricas funcionales para Coding Assistants SLM ===\n")
    for label, cand in cases:
        report = evaluate_completion(cand, REFERENCE)
        print(f"[{label}]")
        print(f"  AST compila        : {report.ast_compiles}")
        print(f"  exact_match        : {report.exact_match:.2f}")
        print(f"  test_pass_rate     : {report.test_pass_rate:.2f}")
        print(f"  code_bleu          : {report.code_bleu:.2f}")
        print(f"  hallucination_rate : {report.hallucination_rate:.2f}")
        _ship_or_rollback(report, label)
        print()

    # Recap del ep.6 (destilar→cuantizar→medir) aplicado a coding assistants:
    print("Recordatorio Ep.6 → Ep.7:")
    print("  • Baseline profesor 12B = techo realista.")
    print("  • Cuantización nf4 → degradación esperada 2-5 pts exact-match.")
    print("  • Misma métrica held-out en cada release mayor.")
    print("  • Regla 3-de-5 + umbrales duros → SLA ejecutable.")