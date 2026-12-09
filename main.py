import sys

sys.dont_write_bytecode = True

from pathlib import Path
from typing import Optional, Sequence

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experimentos.ag_crossovers import algoritmo_genetico_cx, executar_testes_crossovers
from experimentos.experimentos import executar_benchmark_tabela3, main as executar_pipeline


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    Ponto de entrada principal do Projeto-HM.

    Exemplos:
      python main.py                        # Executa o pipeline completo (grid + validação + relatórios)
      python main.py --rapido               # Executa teste rápido de fumaça
      python main.py --limite-tempo 240     # Executa em blocos retomáveis de 4 minutos
      python main.py --tabela3              # Executa validação da Tabela 3 (ótimo = 58.00)
      python main.py --testar-crossovers    # Valida operadores OX, PMX e POX
    """
    executar_pipeline(argv)


if __name__ == "__main__":
    main()
