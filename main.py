import sys

sys.dont_write_bytecode = True

import argparse
import json
import math
import shutil
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scipy import stats as scipy_stats

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experimentos.experimentos import (
    ROTULOS_ORDEM,
    ConfigExperimento,
    _ORIG_AVALIAR,
    aplicar_correcao_holm,
    chamar_algoritmo,
    escrever_csv_dicts,
    hash_instancia,
    instrumentar_avaliacoes,
    obter_ou_criar_instancias,
    validar_solucao_factivel,
)
from gerador import (
    carregar_instancia_txt,
    criar_instancia_tabela3,
    gerar_instancia_sintetica,
    salvar_alocacao_txt,
)
from problema import InstanciaRCPSP, Solucao

OUTDIR_PADRAO = ROOT_DIR / "experimentos" / "resultados"
SEEDS_VALIDACAO = list(range(1000, 1030))  # 30 seeds reservadas (1000..1029)

INSTANCIAS_DISPONIVEIS = ["tabela3", "principal", "especializada", "grande", "muito_grande"]

DESCRICOES_INSTANCIAS = {
    "tabela3": "Validação Tabela 3 (3 tarefas, 2 equipes | ótimo conhecido = 58.00)",
    "principal": "Cenário Principal do Artigo (42 tarefas, 6 equipes, p_cap = 1.00, seed 42)",
    "especializada": "Cenário Especializado (60 tarefas, 8 equipes, p_cap = 0.65, seed 100)",
    "grande": "Cenário Grande (100 tarefas, 15 equipes, p_cap = 1.00, seed 42)",
    "muito_grande": "Cenário Muito Grande (500 tarefas, 75 equipes, p_cap = 1.00, seed 42)",
}

INSTANCIAS_EXTRAS: Dict[str, Dict[str, Any]] = {
    "grande": {
        "arquivo": "instancia_100t_15e_seed42.txt",
        "n_tarefas": 100,
        "n_equipes": 15,
        "prob_capacidade": 1.0,
        "seed": 42,
    },
    "muito_grande": {
        "arquivo": "instancia_500t_75e_seed42.txt",
        "n_tarefas": 500,
        "n_equipes": 75,
        "prob_capacidade": 1.0,
        "seed": 42,
    },
}

# Melhores hiperparâmetros encontrados no grid search a orçamento fixo (B = 18.000 avaliações)
MELHORES_HIPERPARAMETROS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "tabela3": {
        "SA": {"T0": 100.0, "alpha": 0.95, "iter_por_temp": 133, "T_min": 0.1},
        "TS": {"max_iter": 1200, "tam_vizinhanca": 15, "tenure": 25},
        "GA-OX": {"tam_pop": 120, "geracoes": 149, "taxa_mutacao": 0.50, "elitismo": 2, "crossover": "ox"},
        "GA-PMX": {"tam_pop": 120, "geracoes": 149, "taxa_mutacao": 0.50, "elitismo": 2, "crossover": "pmx"},
        "GA-POX": {"tam_pop": 120, "geracoes": 149, "taxa_mutacao": 0.50, "elitismo": 2, "crossover": "pox"},
    },
    "principal": {
        "SA": {"T0": 100.0, "alpha": 0.95, "iter_por_temp": 133, "T_min": 0.1},
        "TS": {"max_iter": 1200, "tam_vizinhanca": 15, "tenure": 25},
        "GA-OX": {"tam_pop": 120, "geracoes": 149, "taxa_mutacao": 0.50, "elitismo": 2, "crossover": "ox"},
        "GA-PMX": {"tam_pop": 60, "geracoes": 299, "taxa_mutacao": 0.50, "elitismo": 2, "crossover": "pmx"},
        "GA-POX": {"tam_pop": 120, "geracoes": 149, "taxa_mutacao": 0.50, "elitismo": 4, "crossover": "pox"},
    },
    "especializada": {
        "SA": {"T0": 100.0, "alpha": 0.85, "iter_por_temp": 419, "T_min": 0.1},
        "TS": {"max_iter": 1200, "tam_vizinhanca": 15, "tenure": 15},
        "GA-OX": {"tam_pop": 120, "geracoes": 149, "taxa_mutacao": 0.50, "elitismo": 4, "crossover": "ox"},
        "GA-PMX": {"tam_pop": 120, "geracoes": 149, "taxa_mutacao": 0.50, "elitismo": 2, "crossover": "pmx"},
        "GA-POX": {"tam_pop": 120, "geracoes": 149, "taxa_mutacao": 0.50, "elitismo": 2, "crossover": "pox"},
    },
    "grande": {
        "SA": {"T0": 100.0, "alpha": 0.95, "iter_por_temp": 133, "T_min": 0.1},
        "TS": {"max_iter": 1200, "tam_vizinhanca": 15, "tenure": 25},
        "GA-OX": {"tam_pop": 120, "geracoes": 149, "taxa_mutacao": 0.50, "elitismo": 2, "crossover": "ox"},
        "GA-PMX": {"tam_pop": 60, "geracoes": 299, "taxa_mutacao": 0.50, "elitismo": 2, "crossover": "pmx"},
        "GA-POX": {"tam_pop": 120, "geracoes": 149, "taxa_mutacao": 0.50, "elitismo": 4, "crossover": "pox"},
    },
    "muito_grande": {
        "SA": {"T0": 100.0, "alpha": 0.95, "iter_por_temp": 133, "T_min": 0.1},
        "TS": {"max_iter": 1200, "tam_vizinhanca": 15, "tenure": 25},
        "GA-OX": {"tam_pop": 120, "geracoes": 149, "taxa_mutacao": 0.50, "elitismo": 2, "crossover": "ox"},
        "GA-PMX": {"tam_pop": 60, "geracoes": 299, "taxa_mutacao": 0.50, "elitismo": 2, "crossover": "pmx"},
        "GA-POX": {"tam_pop": 120, "geracoes": 149, "taxa_mutacao": 0.50, "elitismo": 4, "crossover": "pox"},
    },
}

COMPARACOES_WILCOXON = [
    ("GA-PMX vs GA-OX", "GA-PMX", "GA-OX"),
    ("GA-POX vs GA-OX", "GA-POX", "GA-OX"),
    ("SA vs TS", "SA", "TS"),
    ("SA vs GA-OX", "SA", "GA-OX"),
    ("TS vs GA-OX", "TS", "GA-OX"),
]


def construir_configs_instancia(nome_instancia: str) -> List[ConfigExperimento]:
    mapa = MELHORES_HIPERPARAMETROS[nome_instancia]
    configs: List[ConfigExperimento] = []
    for rot in ROTULOS_ORDEM:
        params = dict(mapa[rot])
        if rot == "SA":
            alg, cx = "SA", ""
            cfg_id = f"SA_T0={int(params['T0'])}_a={params['alpha']:.2f}_ipt={params['iter_por_temp']}"
        elif rot == "TS":
            alg, cx = "TS", ""
            cfg_id = f"TS_tv={params['tam_vizinhanca']}_ten={params['tenure']}_mi={params['max_iter']}"
        else:
            alg = "GA"
            cx = str(params["crossover"])
            cfg_id = (
                f"GA_{cx}_pop={params['tam_pop']}_ger={params['geracoes']}"
                f"_mut={params['taxa_mutacao']:.2f}_eli={params['elitismo']}"
            )
        configs.append(
            ConfigExperimento(
                rotulo=rot,
                algoritmo=alg,
                crossover=cx,
                tipo_config="melhor_grid",
                config_id=cfg_id,
                params=params,
            )
        )
    return configs


def carregar_instancia(nome_instancia: str, pasta_instancias: Path) -> Tuple[InstanciaRCPSP, Path, str]:
    pasta_instancias.mkdir(parents=True, exist_ok=True)
    if nome_instancia == "tabela3":
        caminho = pasta_instancias / "validacao_tabela3.txt"
        if caminho.exists():
            inst = carregar_instancia_txt(caminho)
        else:
            inst, caminho = criar_instancia_tabela3(pasta_saida=str(pasta_instancias))
        return inst, caminho, hash_instancia(inst)
    if nome_instancia in INSTANCIAS_EXTRAS:
        spec = INSTANCIAS_EXTRAS[nome_instancia]
        caminho = pasta_instancias / spec["arquivo"]
        if caminho.exists():
            inst = carregar_instancia_txt(caminho)
        else:
            inst, caminho = gerar_instancia_sintetica(
                n_tarefas=spec["n_tarefas"],
                n_equipes=spec["n_equipes"],
                prob_capacidade=spec["prob_capacidade"],
                seed=spec["seed"],
                pasta_saida=str(pasta_instancias),
            )
        return inst, caminho, hash_instancia(inst)
    info = obter_ou_criar_instancias(pasta_instancias, [nome_instancia])
    return info[nome_instancia]


def executar_instancia(nome_instancia: str, outdir: Path = OUTDIR_PADRAO) -> None:
    pasta_instancias = outdir / "instancias"
    inst, caminho_inst_txt, inst_hash = carregar_instancia(nome_instancia, pasta_instancias)
    configs = construir_configs_instancia(nome_instancia)

    print(f"\n{'=' * 96}")
    print(f"INSTÂNCIA: {nome_instancia.upper()} — {DESCRICOES_INSTANCIAS[nome_instancia]}")
    print(
        f"Hash: {inst_hash} | Seeds: {SEEDS_VALIDACAO[0]}..{SEEDS_VALIDACAO[-1]} "
        f"({len(SEEDS_VALIDACAO)} execuções/algoritmo) | Base: {caminho_inst_txt.name}"
    )
    print(f"{'=' * 96}")
    print("Hiperparâmetros otimizados aplicados:")
    for cfg in configs:
        print(f"  - {cfg.rotulo:<6}: {cfg.parametros_json}")
    print()

    execucoes_csv: List[Dict[str, Any]] = []
    resumo_csv: List[Dict[str, Any]] = []
    custos_por_rotulo: Dict[str, List[float]] = {}
    melhores_para_doc: List[Tuple[ConfigExperimento, int, Solucao, float]] = []

    t_inst_ini = time.perf_counter()

    for cfg in configs:
        t_alg_ini = time.perf_counter()
        custos: List[float] = []
        tempos: List[float] = []
        avals: List[int] = []
        melhor_custo = float("inf")
        melhor_seed = SEEDS_VALIDACAO[0]
        melhor_sol: Optional[Solucao] = None

        for seed in SEEDS_VALIDACAO:
            with instrumentar_avaliacoes() as info:
                t0 = time.perf_counter()
                sol, custo = chamar_algoritmo(inst, cfg, seed=seed)
                tempo_s = time.perf_counter() - t0

            validar_solucao_factivel(inst, sol)
            custo_reconf = _ORIG_AVALIAR(inst, sol)
            assert math.isclose(custo, custo_reconf, rel_tol=1e-12, abs_tol=1e-9), (
                f"Custo divergente em {nome_instancia}/{cfg.rotulo}/seed={seed}: "
                f"{custo} != {custo_reconf}"
            )

            custos.append(custo)
            tempos.append(tempo_s)
            avals.append(int(info["n_avaliacoes"]))

            if (custo < melhor_custo) or (
                math.isclose(custo, melhor_custo, rel_tol=0.0, abs_tol=1e-12)
                and seed < melhor_seed
            ):
                melhor_custo = custo
                melhor_seed = seed
                melhor_sol = sol

            execucoes_csv.append(
                {
                    "instancia": nome_instancia,
                    "instancia_hash": inst_hash,
                    "rotulo": cfg.rotulo,
                    "algoritmo": cfg.algoritmo,
                    "crossover": cfg.crossover,
                    "config_id": cfg.config_id,
                    "parametros": cfg.parametros_json,
                    "seed": seed,
                    "custo": f"{custo:.6f}",
                    "custo_inicial": f"{float(info['custo_inicial']):.6f}",
                    "tempo_s": f"{tempo_s:.6f}",
                    "n_avaliacoes": int(info["n_avaliacoes"]),
                    "permutacao": json.dumps(sol[0], separators=(",", ":")),
                    "alocacao": json.dumps(sol[1], separators=(",", ":")),
                }
            )

        assert melhor_sol is not None
        custos_por_rotulo[cfg.rotulo] = custos
        melhores_para_doc.append((cfg, melhor_seed, melhor_sol, melhor_custo))

        media = statistics.mean(custos)
        desvio = statistics.stdev(custos) if len(custos) > 1 else 0.0
        mediana = statistics.median(custos)
        tempo_med = statistics.mean(tempos)
        tempo_tot = sum(tempos)
        aval_med = statistics.mean(avals)

        resumo_csv.append(
            {
                "instancia": nome_instancia,
                "rotulo": cfg.rotulo,
                "algoritmo": cfg.algoritmo,
                "crossover": cfg.crossover,
                "config_id": cfg.config_id,
                "parametros": cfg.parametros_json,
                "n_seeds": len(SEEDS_VALIDACAO),
                "media": f"{media:.6f}",
                "desvio": f"{desvio:.6f}",
                "mediana": f"{mediana:.6f}",
                "minimo": f"{melhor_custo:.6f}",
                "maximo": f"{max(custos):.6f}",
                "seed_melhor": melhor_seed,
                "tempo_medio_s": f"{tempo_med:.6f}",
                "tempo_total_s": f"{tempo_tot:.6f}",
                "avaliacoes_media": f"{aval_med:.2f}",
            }
        )
        print(
            f"  [OK] {cfg.rotulo:<6} concluído em {time.perf_counter() - t_alg_ini:5.2f}s | "
            f"Média = {media:8.2f} ± {desvio:5.2f} | Melhor = {melhor_custo:8.2f} (seed {melhor_seed})"
        )

    # Tabela comparativa
    print(f"\n--- Resumo Comparativo: {nome_instancia} ({len(SEEDS_VALIDACAO)} seeds) ---")
    print(
        f"{'Algoritmo':<10} | {'Média ± Desvio':>19} | {'Mediana':>9} | "
        f"{'Melhor (Seed)':>17} | {'Pior':>9} | {'Tempo (s)':>9} | {'Aval.':>7}"
    )
    print("-" * 96)
    for row in resumo_csv:
        med_desv = f"{float(row['media']):.2f} ± {float(row['desvio']):.2f}"
        melhor_str = f"{float(row['minimo']):.2f} ({row['seed_melhor']})"
        print(
            f"{row['rotulo']:<10} | {med_desv:>19} | {float(row['mediana']):>9.2f} | "
            f"{melhor_str:>17} | {float(row['maximo']):>9.2f} | "
            f"{float(row['tempo_medio_s']):>9.4f} | {float(row['avaliacoes_media']):>7.0f}"
        )

    # Testes pareados de Wilcoxon + correção de Holm
    parciais_testes: List[Dict[str, Any]] = []
    p_brutos: List[float] = []
    for nome_comp, rot_a, rot_b in COMPARACOES_WILCOXON:
        ca = custos_por_rotulo[rot_a]
        cb = custos_por_rotulo[rot_b]
        diffs = [a - b for a, b in zip(ca, cb)]
        nao_zeros = [d for d in diffs if not math.isclose(d, 0.0, abs_tol=1e-12)]

        vit_a = sum(1 for d in diffs if d < -1e-12)
        vit_b = sum(1 for d in diffs if d > 1e-12)
        emp = len(diffs) - vit_a - vit_b

        if len(nao_zeros) == 0:
            stat_w, p_val = 0.0, 1.0
        else:
            res_w = scipy_stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
            stat_w, p_val = float(res_w.statistic), float(res_w.pvalue)

        media_a = statistics.mean(ca)
        media_b = statistics.mean(cb)
        if math.isclose(media_a, media_b, rel_tol=1e-12, abs_tol=1e-9):
            melhor_med = "empate"
        else:
            melhor_med = rot_a if media_a < media_b else rot_b

        p_brutos.append(p_val)
        parciais_testes.append(
            {
                "instancia": nome_instancia,
                "comparacao": nome_comp,
                "rotulo_a": rot_a,
                "rotulo_b": rot_b,
                "n_pares": len(SEEDS_VALIDACAO),
                "n_diff_nao_zero": len(nao_zeros),
                "media_a": f"{media_a:.6f}",
                "media_b": f"{media_b:.6f}",
                "diff_media_a_menos_b": f"{statistics.mean(diffs):.6f}",
                "diff_mediana_a_menos_b": f"{statistics.median(diffs):.6f}",
                "vitorias_a": vit_a,
                "vitorias_b": vit_b,
                "empates": emp,
                "estatistica_w": f"{stat_w:.4f}",
                "p_valor": p_val,
                "melhor_media": melhor_med,
            }
        )

    p_holm_lista = aplicar_correcao_holm(p_brutos)
    testes_csv: List[Dict[str, Any]] = []
    for item, p_h in zip(parciais_testes, p_holm_lista):
        item["p_valor"] = f"{item['p_valor']:.6e}"
        item["p_holm"] = f"{p_h:.6e}"
        item["significativo_holm_005"] = str(p_h < 0.05)
        testes_csv.append(item)

    print(f"\n--- Testes Pareados (Wilcoxon + Correção de Holm, alpha = 0.05) ---")
    print(
        f"{'Comparação':<18} | {'Diff Média':>10} | {'Placar (A/B/E)':>14} | "
        f"{'W':>7} | {'p-valor':>12} | {'p-Holm':>12} | {'Sig.?':>5} | {'Melhor':<7}"
    )
    print("-" * 96)
    for t in testes_csv:
        placar = f"{t['vitorias_a']}/{t['vitorias_b']}/{t['empates']}"
        sig = "Sim" if t["significativo_holm_005"] == "True" else "Não"
        print(
            f"{t['comparacao']:<18} | {float(t['diff_media_a_menos_b']):>+10.2f} | "
            f"{placar:>14} | {float(t['estatistica_w']):>7.1f} | "
            f"{t['p_valor']:>12} | {t['p_holm']:>12} | {sig:>5} | {t['melhor_media']:<7}"
        )

    # Salvar CSVs e documento .txt da melhor alocação de cada algoritmo
    outdir.mkdir(parents=True, exist_ok=True)
    arq_exec = outdir / f"execucoes_{nome_instancia}.csv"
    arq_resumo = outdir / f"resumo_{nome_instancia}.csv"
    arq_testes = outdir / f"testes_pareados_{nome_instancia}.csv"
    arq_doc = outdir / f"documento_{nome_instancia}.txt"

    escrever_csv_dicts(arq_exec, list(execucoes_csv[0].keys()), execucoes_csv, sep=",")
    escrever_csv_dicts(arq_resumo, list(resumo_csv[0].keys()), resumo_csv, sep=",")
    escrever_csv_dicts(arq_testes, list(testes_csv[0].keys()), testes_csv, sep=",")

    shutil.copyfile(caminho_inst_txt, arq_doc)
    for cfg, m_seed, m_sol, m_custo in melhores_para_doc:
        custo_recalc = _ORIG_AVALIAR(inst, m_sol)
        assert math.isclose(custo_recalc, m_custo, rel_tol=1e-12, abs_tol=1e-9)
        nome_secao = (
            f"{cfg.rotulo} | seed={m_seed} | config={cfg.config_id} "
            f"| params={cfg.parametros_json}"
        )
        salvar_alocacao_txt(arq_doc, nome_secao, inst, m_sol, custo_recalc)

    print(f"\nArquivos gerados em {outdir} (tempo total da instância: {time.perf_counter() - t_inst_ini:.2f}s):")
    print(f"  - {arq_resumo.name}")
    print(f"  - {arq_testes.name}")
    print(f"  - {arq_exec.name}")
    print(f"  - {arq_doc.name}")


def selecionar_instancias_interativo() -> List[str]:
    print("=" * 78)
    print("Projeto-HM — Comparação de Metaheurísticas (Hiperparâmetros Otimizados)")
    print("=" * 78)
    print("Escolha a instância que deseja rodar:")
    mapa_opcoes: Dict[str, List[str]] = {
        "0": [],
        "sair": [],
        "todas": list(INSTANCIAS_DISPONIVEIS),
    }
    for idx, nome in enumerate(INSTANCIAS_DISPONIVEIS, start=1):
        print(f"  [{idx}] {nome:<13} — {DESCRICOES_INSTANCIAS[nome]}")
        mapa_opcoes[str(idx)] = [nome]
        mapa_opcoes[nome] = [nome]

    op_todas = len(INSTANCIAS_DISPONIVEIS) + 1
    print(f"  [{op_todas}] {'todas':<13} — Executar todas as instâncias acima")
    mapa_opcoes[str(op_todas)] = list(INSTANCIAS_DISPONIVEIS)
    print("  [0] Sair")

    nomes_validos = ", ".join(INSTANCIAS_DISPONIVEIS + ["todas"])
    while True:
        try:
            escolha = input(f"\nOpção [1-{op_todas} ou nome da instância]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nExecução cancelada.")
            return []
        if escolha in mapa_opcoes:
            return mapa_opcoes[escolha]
        print(f"Opção inválida. Digite 0-{op_todas} ou o nome da instância ({nomes_validos}).")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Executa SA, Busca Tabu e AG (OX, PMX e POX) com os melhores hiperparâmetros "
            "já configurados como padrão. Basta escolher a instância."
        )
    )
    parser.add_argument(
        "instancia",
        nargs="?",
        choices=INSTANCIAS_DISPONIVEIS + ["todas"],
        default=None,
        help="Instância a executar (se omitida, abre o menu interativo).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.instancia is None:
        escolhidas = selecionar_instancias_interativo()
    elif args.instancia == "todas":
        escolhidas = list(INSTANCIAS_DISPONIVEIS)
    else:
        escolhidas = [args.instancia]

    if not escolhidas:
        return

    for nome_inst in escolhidas:
        executar_instancia(nome_inst)


if __name__ == "__main__":
    main()
