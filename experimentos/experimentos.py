import sys

sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import json
import math
import shutil
import statistics
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from scipy import stats as scipy_stats

EXP_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experimentos import ag_crossovers as ag_cx_mod
import problema
from algoritmos import algoritmo_genetico as ag_mod
from algoritmos import busca_tabu as ts_mod
from algoritmos import simulated_annealing as sa_mod
from gerador import (
    carregar_instancia_txt,
    criar_instancia_tabela3,
    gerar_instancia_sintetica,
    salvar_alocacao_txt,
)
from problema import InstanciaRCPSP, Solucao

_ORIG_AVALIAR = problema.avaliar_solucao
_ORIG_GERAR_INICIAL = problema.gerar_solucao_inicial

ROTULOS_ORDEM = ["SA", "TS", "GA-OX", "GA-PMX", "GA-POX"]

COLUNAS_RESULTADOS = [
    "instancia",
    "instancia_hash",
    "fase",
    "rotulo",
    "algoritmo",
    "crossover",
    "tipo_config",
    "config_id",
    "parametros",
    "seed",
    "custo",
    "custo_inicial",
    "tempo_s",
    "n_avaliacoes",
    "permutacao",
    "alocacao",
]

INSTANCIAS_SPECS: Dict[str, Dict[str, Any]] = {
    "principal": {
        "n_tarefas": 42,
        "n_equipes": 6,
        "prob_capacidade": 1.0,
        "seed": 42,
        "nome_arquivo": "instancia_42t_6e_seed42.txt",
    },
    "especializada": {
        "n_tarefas": 60,
        "n_equipes": 8,
        "prob_capacidade": 0.65,
        "seed": 100,
        "nome_arquivo": "instancia_60t_8e_seed100.txt",
    },
}


@dataclass(frozen=True)
class ConfigExperimento:
    rotulo: str
    algoritmo: str
    crossover: str
    tipo_config: str
    config_id: str
    params: Dict[str, Any]

    @property
    def parametros_json(self) -> str:
        return json.dumps(self.params, separators=(",", ":"), sort_keys=False)


@dataclass
class RegistroExecucao:
    instancia: str
    instancia_hash: str
    fase: str
    rotulo: str
    algoritmo: str
    crossover: str
    tipo_config: str
    config_id: str
    parametros: str
    seed: int
    custo: float
    custo_inicial: float
    tempo_s: float
    n_avaliacoes: int
    permutacao: str
    alocacao: str

    def chave(self) -> Tuple[str, str, str, str, str, int]:
        return (
            self.instancia,
            self.fase,
            self.rotulo,
            self.tipo_config,
            self.config_id,
            self.seed,
        )

    def para_linha_csv(self) -> List[str]:
        return [
            self.instancia,
            self.instancia_hash,
            self.fase,
            self.rotulo,
            self.algoritmo,
            self.crossover,
            self.tipo_config,
            self.config_id,
            self.parametros,
            str(self.seed),
            f"{self.custo:.6f}",
            f"{self.custo_inicial:.6f}",
            f"{self.tempo_s:.6f}",
            str(self.n_avaliacoes),
            self.permutacao,
            self.alocacao,
        ]

    @classmethod
    def de_dict_csv(cls, row: Dict[str, str]) -> "RegistroExecucao":
        return cls(
            instancia=row["instancia"],
            instancia_hash=row["instancia_hash"],
            fase=row["fase"],
            rotulo=row["rotulo"],
            algoritmo=row["algoritmo"],
            crossover=row["crossover"],
            tipo_config=row["tipo_config"],
            config_id=row["config_id"],
            parametros=row["parametros"],
            seed=int(row["seed"]),
            custo=float(row["custo"]),
            custo_inicial=float(row["custo_inicial"]),
            tempo_s=float(row["tempo_s"]),
            n_avaliacoes=int(row["n_avaliacoes"]),
            permutacao=row["permutacao"],
            alocacao=row["alocacao"],
        )


def parse_seeds(spec: str) -> List[int]:
    seeds: List[int] = []
    vistos = set()
    for parte in spec.split(","):
        parte = parte.strip()
        if not parte:
            continue
        if "-" in parte:
            ini_s, fim_s = parte.split("-", 1)
            ini, fim = int(ini_s.strip()), int(fim_s.strip())
            if fim < ini:
                raise ValueError(f"Faixa de seeds inválida (fim < início): {parte!r}")
            faixa: Sequence[int] = range(ini, fim + 1)
        else:
            faixa = [int(parte)]
        for s in faixa:
            if s in vistos:
                raise ValueError(f"Seed duplicada em {spec!r}: {s}")
            vistos.add(s)
            seeds.append(s)
    if not seeds:
        raise ValueError(f"Nenhuma seed válida informada em {spec!r}")
    return seeds


def hash_instancia(inst: InstanciaRCPSP) -> str:
    """Calcula SHA-256 canônico dos dados estruturados da instância (independente de timestamp)."""
    payload = {
        "num_equipes": inst.num_equipes,
        "disponibilidade": [round(float(r), 6) for r in inst.disponibilidade],
        "tarefas": [
            {
                "id": t.id,
                "tipo": t.tipo,
                "impacto": t.impacto,
                "sla": round(float(t.sla), 6),
                "duracao": round(float(t.duracao), 6),
                "complexidade": int(t.complexidade),
                "relevancia": int(t.relevancia),
                "peso": round(float(t.peso), 6),
            }
            for t in inst.tarefas
        ],
        "capacidade": inst.capacidade,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def obter_ou_criar_instancias(
    pasta_instancias: Path, nomes: List[str]
) -> Dict[str, Tuple[InstanciaRCPSP, Path, str]]:
    pasta_instancias.mkdir(parents=True, exist_ok=True)
    resultado: Dict[str, Tuple[InstanciaRCPSP, Path, str]] = {}
    for nome in nomes:
        if nome not in INSTANCIAS_SPECS:
            raise ValueError(
                f"Instância desconhecida: {nome!r}. Opções: {list(INSTANCIAS_SPECS.keys())}"
            )
        spec = INSTANCIAS_SPECS[nome]
        caminho = pasta_instancias / spec["nome_arquivo"]
        if caminho.exists():
            inst = carregar_instancia_txt(caminho)
        else:
            inst, caminho = gerar_instancia_sintetica(
                n_tarefas=spec["n_tarefas"],
                n_equipes=spec["n_equipes"],
                prob_capacidade=spec["prob_capacidade"],
                seed=spec["seed"],
                pasta_saida=str(pasta_instancias),
                nome_arquivo=spec["nome_arquivo"],
            )
        resultado[nome] = (inst, caminho, hash_instancia(inst))
    return resultado


def contar_niveis_sa(T0: float, alpha: float, T_min: float = 0.1) -> int:
    n_niveis = 0
    T = float(T0)
    while T >= T_min:
        n_niveis += 1
        T *= alpha
    return n_niveis


def obter_eixos_grid(rapido: bool = False) -> Dict[str, Any]:
    if rapido:
        return {
            "sa_T0": [100.0, 1000.0],
            "sa_alpha": [0.90, 0.95],
            "sa_T_min": 0.1,
            "ts_tam_vizinhanca": [30, 45],
            "ts_tenure": [10, 15],
            "ga_crossover": ["ox", "pmx", "pox"],
            "ga_tam_pop": [30, 60],
            "ga_taxa_mutacao": [0.10, 0.25],
            "ga_elitismo": [4],
        }
    return {
        "sa_T0": [100.0, 500.0, 1000.0, 5000.0],
        "sa_alpha": [0.85, 0.90, 0.95, 0.98],
        "sa_T_min": 0.1,
        "ts_tam_vizinhanca": [15, 30, 45, 90, 180],
        "ts_tenure": [5, 10, 15, 25, 40],
        "ga_crossover": ["ox", "pmx", "pox"],
        "ga_tam_pop": [30, 60, 120],
        "ga_taxa_mutacao": [0.10, 0.25, 0.50],
        "ga_elitismo": [2, 4, 8],
    }


def construir_grid(orcamento: int, rapido: bool = False) -> List[ConfigExperimento]:
    eixos = obter_eixos_grid(rapido=rapido)
    configs: List[ConfigExperimento] = []

    T_min = float(eixos["sa_T_min"])
    for T0 in eixos["sa_T0"]:
        for alpha in eixos["sa_alpha"]:
            n_niveis = contar_niveis_sa(T0=T0, alpha=alpha, T_min=T_min)
            iter_por_temp = max(1, round(orcamento / n_niveis))
            cfg_id = f"SA_T0={int(T0)}_a={alpha:.2f}_ipt={iter_por_temp}"
            configs.append(
                ConfigExperimento(
                    rotulo="SA",
                    algoritmo="SA",
                    crossover="",
                    tipo_config="grid",
                    config_id=cfg_id,
                    params={
                        "T0": float(T0),
                        "alpha": float(alpha),
                        "iter_por_temp": int(iter_por_temp),
                        "T_min": T_min,
                    },
                )
            )

    for tam_viz in eixos["ts_tam_vizinhanca"]:
        max_iter = max(1, orcamento // int(tam_viz))
        for tenure in eixos["ts_tenure"]:
            cfg_id = f"TS_tv={tam_viz}_ten={tenure}_mi={max_iter}"
            configs.append(
                ConfigExperimento(
                    rotulo="TS",
                    algoritmo="TS",
                    crossover="",
                    tipo_config="grid",
                    config_id=cfg_id,
                    params={
                        "max_iter": int(max_iter),
                        "tam_vizinhanca": int(tam_viz),
                        "tenure": int(tenure),
                    },
                )
            )

    for cx in eixos["ga_crossover"]:
        rotulo = f"GA-{cx.upper()}"
        for tam_pop in eixos["ga_tam_pop"]:
            geracoes = max(1, round((orcamento - int(tam_pop)) / int(tam_pop)))
            for taxa_mut in eixos["ga_taxa_mutacao"]:
                for elit in eixos["ga_elitismo"]:
                    cfg_id = (
                        f"GA_{cx}_pop={tam_pop}_ger={geracoes}"
                        f"_mut={taxa_mut:.2f}_eli={elit}"
                    )
                    configs.append(
                        ConfigExperimento(
                            rotulo=rotulo,
                            algoritmo="GA",
                            crossover=cx,
                            tipo_config="grid",
                            config_id=cfg_id,
                            params={
                                "tam_pop": int(tam_pop),
                                "geracoes": int(geracoes),
                                "taxa_mutacao": float(taxa_mut),
                                "elitismo": int(elit),
                                "crossover": cx,
                            },
                        )
                    )

    return configs


def construir_configs_padrao() -> Dict[str, ConfigExperimento]:
    """Configurações padrão do repositório: SA 1000/0.95/100; TS 400/45/15; AG 60/300/0.25/4."""
    padroes: Dict[str, ConfigExperimento] = {
        "SA": ConfigExperimento(
            rotulo="SA",
            algoritmo="SA",
            crossover="",
            tipo_config="padrao",
            config_id="SA_padrao_T0=1000_a=0.95_ipt=100",
            params={
                "T0": 1000.0,
                "alpha": 0.95,
                "iter_por_temp": 100,
                "T_min": 0.1,
            },
        ),
        "TS": ConfigExperimento(
            rotulo="TS",
            algoritmo="TS",
            crossover="",
            tipo_config="padrao",
            config_id="TS_padrao_tv=45_ten=15_mi=400",
            params={
                "max_iter": 400,
                "tam_vizinhanca": 45,
                "tenure": 15,
            },
        ),
    }
    for cx in ["ox", "pmx", "pox"]:
        rot = f"GA-{cx.upper()}"
        padroes[rot] = ConfigExperimento(
            rotulo=rot,
            algoritmo="GA",
            crossover=cx,
            tipo_config="padrao",
            config_id=f"GA_{cx}_padrao_pop=60_ger=300_mut=0.25_eli=4",
            params={
                "tam_pop": 60,
                "geracoes": 300,
                "taxa_mutacao": 0.25,
                "elitismo": 4,
                "crossover": cx,
            },
        )
    return padroes


def detectar_bordas_parametros(
    algoritmo: str, params: Dict[str, Any], rapido: bool = False
) -> Tuple[bool, str]:
    eixos = obter_eixos_grid(rapido=rapido)
    mapa_eixos: List[Tuple[str, Sequence[float]]] = []
    if algoritmo == "SA":
        mapa_eixos = [
            ("T0", eixos["sa_T0"]),
            ("alpha", eixos["sa_alpha"]),
        ]
    elif algoritmo == "TS":
        mapa_eixos = [
            ("tam_vizinhanca", eixos["ts_tam_vizinhanca"]),
            ("tenure", eixos["ts_tenure"]),
        ]
    elif algoritmo == "GA":
        mapa_eixos = [
            ("tam_pop", eixos["ga_tam_pop"]),
            ("taxa_mutacao", eixos["ga_taxa_mutacao"]),
            ("elitismo", eixos["ga_elitismo"]),
        ]

    bordas: List[str] = []
    for nome_p, dominio in mapa_eixos:
        if len(dominio) < 2:
            continue
        val = float(params[nome_p])
        vmin = float(min(dominio))
        vmax = float(max(dominio))
        if math.isclose(val, vmin, rel_tol=1e-9, abs_tol=1e-9):
            bordas.append(f"{nome_p}={params[nome_p]} (min)")
        elif math.isclose(val, vmax, rel_tol=1e-9, abs_tol=1e-9):
            bordas.append(f"{nome_p}={params[nome_p]} (max)")

    return (len(bordas) > 0, " | ".join(bordas))


@contextmanager
def instrumentar_avaliacoes() -> Iterator[Dict[str, Any]]:
    estado: Dict[str, Any] = {"n_avaliacoes": 0, "custo_inicial": None}

    def avaliar_instrumentado(inst: InstanciaRCPSP, sol: Solucao) -> float:
        custo = _ORIG_AVALIAR(inst, sol)
        estado["n_avaliacoes"] += 1
        if estado["n_avaliacoes"] == 1:
            estado["custo_inicial"] = custo
        return custo

    modulos = [problema, sa_mod, ts_mod, ag_mod, ag_cx_mod]
    anteriores = [(m, getattr(m, "avaliar_solucao")) for m in modulos]
    try:
        for m in modulos:
            setattr(m, "avaliar_solucao", avaliar_instrumentado)
        yield estado
    finally:
        for m, fn_ant in anteriores:
            setattr(m, "avaliar_solucao", fn_ant)


def validar_solucao_factivel(inst: InstanciaRCPSP, sol: Solucao) -> None:
    perm, aloc = sol
    n = len(inst.tarefas)
    if len(perm) != n or sorted(perm) != list(range(n)):
        raise AssertionError(f"Permutação inválida devolvida pelo algoritmo: {perm}")
    if len(aloc) != n:
        raise AssertionError(f"Tamanho do vetor de alocação inválido: {len(aloc)} != {n}")
    for tarefa_id, eq in enumerate(aloc):
        if not (0 <= eq < inst.num_equipes) or inst.capacidade[tarefa_id][eq] != 1:
            raise AssertionError(
                f"Alocação inválida: tarefa {tarefa_id} alocada à equipe {eq} sem capacidade"
            )


def chamar_algoritmo(
    inst: InstanciaRCPSP, cfg: ConfigExperimento, seed: int
) -> Tuple[Solucao, float]:
    p = cfg.params
    if cfg.algoritmo == "SA":
        return sa_mod.simulated_annealing(
            inst,
            T0=float(p["T0"]),
            alpha=float(p["alpha"]),
            iter_por_temp=int(p["iter_por_temp"]),
            T_min=float(p["T_min"]),
            seed=seed,
        )
    if cfg.algoritmo == "TS":
        return ts_mod.busca_tabu(
            inst,
            max_iter=int(p["max_iter"]),
            tam_vizinhanca=int(p["tam_vizinhanca"]),
            tenure=int(p["tenure"]),
            seed=seed,
        )
    if cfg.algoritmo == "GA":
        return ag_cx_mod.algoritmo_genetico_cx(
            inst,
            tam_pop=int(p["tam_pop"]),
            geracoes=int(p["geracoes"]),
            taxa_mutacao=float(p["taxa_mutacao"]),
            elitismo=int(p["elitismo"]),
            seed=seed,
            crossover=str(p["crossover"]),
            k_torneio=3,
        )
    raise ValueError(f"Algoritmo desconhecido: {cfg.algoritmo!r}")


def executar_uma_config(
    nome_instancia: str,
    inst_hash: str,
    inst: InstanciaRCPSP,
    fase: str,
    cfg: ConfigExperimento,
    seed: int,
    salvar_solucao: bool,
) -> RegistroExecucao:
    with instrumentar_avaliacoes() as info:
        t0 = time.perf_counter()
        sol, custo = chamar_algoritmo(inst, cfg, seed=seed)
        tempo_s = time.perf_counter() - t0

    validar_solucao_factivel(inst, sol)
    custo_recalculado = _ORIG_AVALIAR(inst, sol)
    assert math.isclose(
        custo, custo_recalculado, rel_tol=1e-12, abs_tol=1e-9
    ), f"Custo retornado ({custo}) difere de avaliar_solucao ({custo_recalculado})"

    assert info["custo_inicial"] is not None and info["n_avaliacoes"] >= 1

    perm_str = json.dumps(sol[0], separators=(",", ":")) if salvar_solucao else ""
    aloc_str = json.dumps(sol[1], separators=(",", ":")) if salvar_solucao else ""

    return RegistroExecucao(
        instancia=nome_instancia,
        instancia_hash=inst_hash,
        fase=fase,
        rotulo=cfg.rotulo,
        algoritmo=cfg.algoritmo,
        crossover=cfg.crossover,
        tipo_config=cfg.tipo_config,
        config_id=cfg.config_id,
        parametros=cfg.parametros_json,
        seed=seed,
        custo=custo,
        custo_inicial=float(info["custo_inicial"]),
        tempo_s=tempo_s,
        n_avaliacoes=int(info["n_avaliacoes"]),
        permutacao=perm_str,
        alocacao=aloc_str,
    )


def detectar_separador_arquivo(caminho_csv: Path, sep_padrao: str) -> str:
    if not caminho_csv.exists() or caminho_csv.stat().st_size == 0:
        return sep_padrao
    primeira_linha = caminho_csv.open("r", encoding="utf-8").readline().strip()
    if primeira_linha.startswith("instancia;instancia_hash"):
        return ";"
    if primeira_linha.startswith("instancia,instancia_hash"):
        return ","
    return sep_padrao


def carregar_resultados_existentes(
    caminho_csv: Path, sep_esperado: str, exigir_mesmo_sep: bool = True
) -> Dict[Tuple[str, str, str, str, str, int], RegistroExecucao]:
    registros: Dict[Tuple[str, str, str, str, str, int], RegistroExecucao] = {}
    if not caminho_csv.exists() or caminho_csv.stat().st_size == 0:
        return registros

    sep_arq = detectar_separador_arquivo(caminho_csv, sep_esperado)
    if exigir_mesmo_sep and sep_arq != sep_esperado:
        raise ValueError(
            f"O arquivo {caminho_csv} já existe com separador {sep_arq!r}, "
            f"mas foi solicitado --sep {sep_esperado!r}. Use o mesmo --sep para retomar."
        )

    with caminho_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=sep_arq)
        if reader.fieldnames != COLUNAS_RESULTADOS:
            raise ValueError(
                f"Cabeçalho inesperado em {caminho_csv}: {reader.fieldnames}"
            )
        for row in reader:
            reg = RegistroExecucao.de_dict_csv(row)
            registros[reg.chave()] = reg
    return registros


def rodar_lote_execucoes(
    caminho_csv: Path,
    sep: str,
    registros_existentes: Dict[Tuple[str, str, str, str, str, int], RegistroExecucao],
    tarefas_pendentes: List[Tuple[str, str, InstanciaRCPSP, str, ConfigExperimento, int, bool]],
    t_inicio_global: float,
    limite_tempo: Optional[float],
    nome_etapa: str,
    total_etapa: int,
) -> bool:
    if not tarefas_pendentes:
        print(f"[{nome_etapa}] Todas as {total_etapa} execuções já estavam gravadas.")
        return True

    caminho_csv.parent.mkdir(parents=True, exist_ok=True)
    escrever_cabecalho = not caminho_csv.exists() or caminho_csv.stat().st_size == 0

    ja_feitas = total_etapa - len(tarefas_pendentes)
    novas_feitas = 0
    t_ultimo_log = time.perf_counter()

    with caminho_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter=sep)
        if escrever_cabecalho:
            writer.writerow(COLUNAS_RESULTADOS)
            f.flush()

        for (
            nome_inst,
            inst_hash,
            inst,
            fase,
            cfg,
            seed,
            salvar_sol,
        ) in tarefas_pendentes:
            if limite_tempo is not None and (time.perf_counter() - t_inicio_global) >= limite_tempo:
                concluidas = ja_feitas + novas_feitas
                print(
                    f"[{nome_etapa}] Tempo limite ({limite_tempo:.1f}s) atingido: "
                    f"{concluidas}/{total_etapa} execuções concluídas (+{novas_feitas} nesta rodada)."
                )
                return False

            reg = executar_uma_config(
                nome_instancia=nome_inst,
                inst_hash=inst_hash,
                inst=inst,
                fase=fase,
                cfg=cfg,
                seed=seed,
                salvar_solucao=salvar_sol,
            )
            writer.writerow(reg.para_linha_csv())
            f.flush()
            registros_existentes[reg.chave()] = reg
            novas_feitas += 1

            agora = time.perf_counter()
            if (agora - t_ultimo_log) >= 15.0 or (ja_feitas + novas_feitas) == total_etapa:
                concluidas = ja_feitas + novas_feitas
                decorrido = agora - t_inicio_global
                print(
                    f"[{nome_etapa}] Progresso: {concluidas}/{total_etapa} "
                    f"(+{novas_feitas} novas | {decorrido:.1f}s decorridos)"
                )
                t_ultimo_log = agora

    return True


def resumir_grid_e_selecionar_melhores(
    registros: Dict[Tuple[str, str, str, str, str, int], RegistroExecucao],
    instancias: List[str],
    grid_configs: List[ConfigExperimento],
    seeds_grid: List[int],
    rapido: bool,
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, str], ConfigExperimento]]:
    resumo_linhas: List[Dict[str, Any]] = []
    melhores_cfg: Dict[Tuple[str, str], ConfigExperimento] = {}

    for nome_inst in instancias:
        por_rotulo: Dict[str, List[Tuple[Dict[str, Any], ConfigExperimento]]] = {
            r: [] for r in ROTULOS_ORDEM
        }
        for cfg in grid_configs:
            regs = []
            for s in seeds_grid:
                chave = (nome_inst, "grid", cfg.rotulo, "grid", cfg.config_id, s)
                if chave not in registros:
                    raise RuntimeError(
                        f"Grid incompleto para ({nome_inst}, {cfg.config_id}, seed={s}). "
                        f"Conclua a fase 'grid' antes de selecionar vencedores."
                    )
                regs.append(registros[chave])

            custos = [r.custo for r in regs]
            tempos = [r.tempo_s for r in regs]
            avals = [r.n_avaliacoes for r in regs]
            media = statistics.mean(custos)
            desvio = statistics.stdev(custos) if len(custos) > 1 else 0.0
            mediana = statistics.median(custos)
            melhor_reg = min(regs, key=lambda r: (r.custo, r.seed))
            maximo = max(custos)
            na_borda, params_borda = detectar_bordas_parametros(
                cfg.algoritmo, cfg.params, rapido=rapido
            )

            info = {
                "instancia": nome_inst,
                "rotulo": cfg.rotulo,
                "algoritmo": cfg.algoritmo,
                "crossover": cfg.crossover,
                "config_id": cfg.config_id,
                "parametros": cfg.parametros_json,
                "n_seeds": len(regs),
                "media": media,
                "desvio": desvio,
                "mediana": mediana,
                "minimo": melhor_reg.custo,
                "maximo": maximo,
                "seed_melhor": melhor_reg.seed,
                "tempo_medio_s": statistics.mean(tempos),
                "avaliacoes_media": statistics.mean(avals),
                "na_borda": na_borda,
                "parametros_na_borda": params_borda,
            }
            por_rotulo[cfg.rotulo].append((info, cfg))

        for rot in ROTULOS_ORDEM:
            candidatos = por_rotulo[rot]
            candidatos.sort(
                key=lambda par: (par[0]["media"], par[0]["desvio"], par[0]["config_id"])
            )
            for info, _ in candidatos:
                resumo_linhas.append(info)
            vencedor_info, vencedor_cfg = candidatos[0]
            melhores_cfg[(nome_inst, rot)] = ConfigExperimento(
                rotulo=vencedor_cfg.rotulo,
                algoritmo=vencedor_cfg.algoritmo,
                crossover=vencedor_cfg.crossover,
                tipo_config="melhor_grid",
                config_id=vencedor_cfg.config_id,
                params=dict(vencedor_cfg.params),
            )

    return resumo_linhas, melhores_cfg


def aplicar_correcao_holm(p_valores: List[float]) -> List[float]:
    m = len(p_valores)
    if m == 0:
        return []
    ordem = sorted(range(m), key=lambda i: p_valores[i])
    ajustados = [0.0] * m
    acum = 0.0
    for rank, idx_orig in enumerate(ordem):
        fator = m - rank
        val = fator * p_valores[idx_orig]
        acum = max(acum, val)
        ajustados[idx_orig] = min(1.0, acum)
    return ajustados


def escrever_csv_dicts(
    caminho: Path, colunas: List[str], linhas: List[Dict[str, Any]], sep: str
) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=colunas, delimiter=sep)
        writer.writeheader()
        for row in linhas:
            writer.writerow(row)


def formatar_linha_resumo_grid(info: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "instancia": info["instancia"],
        "rotulo": info["rotulo"],
        "algoritmo": info["algoritmo"],
        "crossover": info["crossover"],
        "config_id": info["config_id"],
        "parametros": info["parametros"],
        "n_seeds": info["n_seeds"],
        "media": f"{info['media']:.6f}",
        "desvio": f"{info['desvio']:.6f}",
        "mediana": f"{info['mediana']:.6f}",
        "minimo": f"{info['minimo']:.6f}",
        "maximo": f"{info['maximo']:.6f}",
        "seed_melhor": info["seed_melhor"],
        "tempo_medio_s": f"{info['tempo_medio_s']:.6f}",
        "avaliacoes_media": f"{info['avaliacoes_media']:.2f}",
        "na_borda": str(info["na_borda"]),
        "parametros_na_borda": info["parametros_na_borda"],
    }


def salvar_tabelas_grid(
    outdir: Path,
    sep: str,
    resumo_linhas: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    colunas = [
        "instancia",
        "rotulo",
        "algoritmo",
        "crossover",
        "config_id",
        "parametros",
        "n_seeds",
        "media",
        "desvio",
        "mediana",
        "minimo",
        "maximo",
        "seed_melhor",
        "tempo_medio_s",
        "avaliacoes_media",
        "na_borda",
        "parametros_na_borda",
    ]
    escrever_csv_dicts(
        outdir / "resumo_grid.csv",
        colunas,
        [formatar_linha_resumo_grid(x) for x in resumo_linhas],
        sep=sep,
    )

    vistos = set()
    melhores_infos: List[Dict[str, Any]] = []
    for info in resumo_linhas:
        chave = (info["instancia"], info["rotulo"])
        if chave not in vistos:
            vistos.add(chave)
            melhores_infos.append(info)

    escrever_csv_dicts(
        outdir / "melhores_do_grid.csv",
        colunas,
        [formatar_linha_resumo_grid(x) for x in melhores_infos],
        sep=sep,
    )
    return melhores_infos


def gerar_relatorios_validacao(
    outdir: Path,
    sep: str,
    registros: Dict[Tuple[str, str, str, str, str, int], RegistroExecucao],
    instancias: List[str],
    melhores_cfg: Dict[Tuple[str, str], ConfigExperimento],
    configs_padrao: Dict[str, ConfigExperimento],
    seeds_validacao: List[int],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    colunas_val = [
        "instancia",
        "rotulo",
        "algoritmo",
        "crossover",
        "tipo_config",
        "config_id",
        "parametros",
        "n_seeds",
        "media",
        "desvio",
        "mediana",
        "minimo",
        "maximo",
        "seed_melhor",
        "tempo_medio_s",
        "tempo_total_s",
        "avaliacoes_media",
    ]
    linhas_val: List[Dict[str, Any]] = []
    series_por_chave: Dict[Tuple[str, str, str], Dict[int, RegistroExecucao]] = {}

    for nome_inst in instancias:
        for tipo_cfg in ["melhor_grid", "padrao"]:
            for rot in ROTULOS_ORDEM:
                cfg = (
                    melhores_cfg[(nome_inst, rot)]
                    if tipo_cfg == "melhor_grid"
                    else configs_padrao[rot]
                )
                mapa_seed: Dict[int, RegistroExecucao] = {}
                regs: List[RegistroExecucao] = []
                for s in seeds_validacao:
                    chave = (nome_inst, "validacao", rot, tipo_cfg, cfg.config_id, s)
                    if chave not in registros:
                        raise RuntimeError(
                            f"Validação incompleta para ({nome_inst}, {rot}, {tipo_cfg}, seed={s})."
                        )
                    reg = registros[chave]
                    regs.append(reg)
                    mapa_seed[s] = reg

                series_por_chave[(nome_inst, rot, tipo_cfg)] = mapa_seed

                custos = [r.custo for r in regs]
                tempos = [r.tempo_s for r in regs]
                avals = [r.n_avaliacoes for r in regs]
                melhor_reg = min(regs, key=lambda r: (r.custo, r.seed))

                linhas_val.append(
                    {
                        "instancia": nome_inst,
                        "rotulo": rot,
                        "algoritmo": cfg.algoritmo,
                        "crossover": cfg.crossover,
                        "tipo_config": tipo_cfg,
                        "config_id": cfg.config_id,
                        "parametros": cfg.parametros_json,
                        "n_seeds": len(regs),
                        "media": f"{statistics.mean(custos):.6f}",
                        "desvio": f"{(statistics.stdev(custos) if len(custos) > 1 else 0.0):.6f}",
                        "mediana": f"{statistics.median(custos):.6f}",
                        "minimo": f"{melhor_reg.custo:.6f}",
                        "maximo": f"{max(custos):.6f}",
                        "seed_melhor": melhor_reg.seed,
                        "tempo_medio_s": f"{statistics.mean(tempos):.6f}",
                        "tempo_total_s": f"{sum(tempos):.6f}",
                        "avaliacoes_media": f"{statistics.mean(avals):.2f}",
                    }
                )

    escrever_csv_dicts(outdir / "resumo_validacao.csv", colunas_val, linhas_val, sep=sep)

    # Testes pareados por seed (Wilcoxon signed-rank + correção de Holm por instância)
    pares_comparacao = [
        ("GA-PMX vs GA-OX (padrao)", "GA-PMX", "GA-OX", "padrao"),
        ("GA-POX vs GA-OX (padrao)", "GA-POX", "GA-OX", "padrao"),
        ("GA-PMX vs GA-OX (melhor_grid)", "GA-PMX", "GA-OX", "melhor_grid"),
        ("GA-POX vs GA-OX (melhor_grid)", "GA-POX", "GA-OX", "melhor_grid"),
        ("SA vs TS (melhor_grid)", "SA", "TS", "melhor_grid"),
        ("SA vs GA-OX (melhor_grid)", "SA", "GA-OX", "melhor_grid"),
        ("TS vs GA-OX (melhor_grid)", "TS", "GA-OX", "melhor_grid"),
    ]

    colunas_testes = [
        "instancia",
        "comparacao",
        "rotulo_a",
        "rotulo_b",
        "tipo_config",
        "n_pares",
        "n_diff_nao_zero",
        "media_a",
        "media_b",
        "diff_media_a_menos_b",
        "diff_mediana_a_menos_b",
        "vitorias_a",
        "vitorias_b",
        "empates",
        "estatistica_w",
        "p_valor",
        "p_holm",
        "significativo_holm_005",
        "melhor_media",
    ]
    linhas_testes: List[Dict[str, Any]] = []

    for nome_inst in instancias:
        parciais_inst: List[Dict[str, Any]] = []
        p_brutos: List[float] = []

        for nome_comp, rot_a, rot_b, tipo_cfg in pares_comparacao:
            serie_a = series_por_chave[(nome_inst, rot_a, tipo_cfg)]
            serie_b = series_por_chave[(nome_inst, rot_b, tipo_cfg)]

            custos_a = [serie_a[s].custo for s in seeds_validacao]
            custos_b = [serie_b[s].custo for s in seeds_validacao]
            diffs = [a - b for a, b in zip(custos_a, custos_b)]
            nao_zeros = [d for d in diffs if not math.isclose(d, 0.0, abs_tol=1e-12)]

            vitorias_a = sum(1 for d in diffs if d < -1e-12)
            vitorias_b = sum(1 for d in diffs if d > 1e-12)
            empates = len(diffs) - vitorias_a - vitorias_b

            if len(nao_zeros) == 0:
                stat_w = 0.0
                p_val = 1.0
            else:
                res_w = scipy_stats.wilcoxon(
                    diffs, zero_method="wilcox", alternative="two-sided"
                )
                stat_w = float(res_w.statistic)
                p_val = float(res_w.pvalue)

            media_a = statistics.mean(custos_a)
            media_b = statistics.mean(custos_b)
            if math.isclose(media_a, media_b, rel_tol=1e-12, abs_tol=1e-9):
                melhor_media = "empate"
            else:
                melhor_media = rot_a if media_a < media_b else rot_b

            p_brutos.append(p_val)
            parciais_inst.append(
                {
                    "instancia": nome_inst,
                    "comparacao": nome_comp,
                    "rotulo_a": rot_a,
                    "rotulo_b": rot_b,
                    "tipo_config": tipo_cfg,
                    "n_pares": len(seeds_validacao),
                    "n_diff_nao_zero": len(nao_zeros),
                    "media_a": f"{media_a:.6f}",
                    "media_b": f"{media_b:.6f}",
                    "diff_media_a_menos_b": f"{statistics.mean(diffs):.6f}",
                    "diff_mediana_a_menos_b": f"{statistics.median(diffs):.6f}",
                    "vitorias_a": vitorias_a,
                    "vitorias_b": vitorias_b,
                    "empates": empates,
                    "estatistica_w": f"{stat_w:.4f}",
                    "p_valor": p_val,
                    "melhor_media": melhor_media,
                }
            )

        p_holm_lista = aplicar_correcao_holm(p_brutos)
        for item, p_h in zip(parciais_inst, p_holm_lista):
            item["p_holm"] = f"{p_h:.6e}"
            item["significativo_holm_005"] = str(p_h < 0.05)
            item["p_valor"] = f"{item['p_valor']:.6e}"
            linhas_testes.append(item)

    escrever_csv_dicts(
        outdir / "testes_pareados.csv", colunas_testes, linhas_testes, sep=sep
    )
    return linhas_val, linhas_testes


def gerar_documentos_melhor_seed(
    outdir: Path,
    sep: str,
    instancias_info: Dict[str, Tuple[InstanciaRCPSP, Path, str]],
    instancias: List[str],
    registros: Dict[Tuple[str, str, str, str, str, int], RegistroExecucao],
    melhores_cfg: Dict[Tuple[str, str], ConfigExperimento],
    seeds_validacao: List[int],
) -> List[Dict[str, Any]]:
    colunas = [
        "instancia",
        "rotulo",
        "algoritmo",
        "crossover",
        "tipo_config",
        "config_id",
        "parametros",
        "melhor_seed",
        "custo_csv",
        "custo_recalculado",
        "diferenca_abs",
        "conferencia_ok",
        "arquivo_documento",
    ]
    linhas_melhor_seed: List[Dict[str, Any]] = []

    for nome_inst in instancias:
        inst, caminho_inst_txt, _ = instancias_info[nome_inst]
        doc_path = outdir / f"documento_{nome_inst}.txt"
        shutil.copyfile(caminho_inst_txt, doc_path)

        for rot in ROTULOS_ORDEM:
            cfg = melhores_cfg[(nome_inst, rot)]
            regs = [
                registros[(nome_inst, "validacao", rot, "melhor_grid", cfg.config_id, s)]
                for s in seeds_validacao
            ]
            # Menor penalidade; desempate: menor seed
            melhor_reg = min(regs, key=lambda r: (r.custo, r.seed))

            if not melhor_reg.permutacao or not melhor_reg.alocacao:
                raise RuntimeError(
                    f"Solução (permutação/alocação) ausente no CSV para "
                    f"{nome_inst}, {rot}, seed={melhor_reg.seed}"
                )

            perm = json.loads(melhor_reg.permutacao)
            aloc = json.loads(melhor_reg.alocacao)
            sol: Solucao = (perm, aloc)
            validar_solucao_factivel(inst, sol)

            custo_recalc = _ORIG_AVALIAR(inst, sol)
            diff_abs = abs(custo_recalc - melhor_reg.custo)
            conf_ok = diff_abs <= 1e-4
            if not conf_ok:
                raise AssertionError(
                    f"Custo recalculado ({custo_recalc}) difere do CSV ({melhor_reg.custo}) "
                    f"em {nome_inst} {rot} seed={melhor_reg.seed}"
                )

            nome_secao = (
                f"{rot} | seed={melhor_reg.seed} | config={cfg.config_id} "
                f"| params={cfg.parametros_json}"
            )
            salvar_alocacao_txt(doc_path, nome_secao, inst, sol, custo_recalc)

            linhas_melhor_seed.append(
                {
                    "instancia": nome_inst,
                    "rotulo": rot,
                    "algoritmo": cfg.algoritmo,
                    "crossover": cfg.crossover,
                    "tipo_config": "melhor_grid",
                    "config_id": cfg.config_id,
                    "parametros": cfg.parametros_json,
                    "melhor_seed": melhor_reg.seed,
                    "custo_csv": f"{melhor_reg.custo:.6f}",
                    "custo_recalculado": f"{custo_recalc:.6f}",
                    "diferenca_abs": f"{diff_abs:.2e}",
                    "conferencia_ok": str(conf_ok),
                    "arquivo_documento": doc_path.name,
                }
            )

    escrever_csv_dicts(
        outdir / "melhor_seed_por_algoritmo.csv",
        colunas,
        linhas_melhor_seed,
        sep=sep,
    )
    return linhas_melhor_seed


def verificar_solucao_inicial_ativa(
    inst: InstanciaRCPSP, seeds_teste: List[int]
) -> Tuple[bool, str]:
    """
    Instrumenta gerar_solucao_inicial para comprovar que SA, TS e AG (original + OX/PMX/POX)
    constroem exatamente o mesmo par (perm, aloc) inicial para a mesma seed.
    """
    modulos = [problema, sa_mod, ts_mod, ag_mod, ag_cx_mod]

    for s in seeds_teste:
        primeiras: Dict[str, Solucao] = {}

        def capturar(nome_alg: str, fn_exec):
            capturado: List[Solucao] = []

            def wrapper_ini(inst_arg, rng_arg):
                sol_ini = _ORIG_GERAR_INICIAL(inst_arg, rng_arg)
                if not capturado:
                    capturado.append((sol_ini[0][:], sol_ini[1][:]))
                return sol_ini

            ant = [(m, getattr(m, "gerar_solucao_inicial")) for m in modulos if hasattr(m, "gerar_solucao_inicial")]
            try:
                for m, _ in ant:
                    setattr(m, "gerar_solucao_inicial", wrapper_ini)
                fn_exec()
            finally:
                for m, fn_a in ant:
                    setattr(m, "gerar_solucao_inicial", fn_a)
            primeiras[nome_alg] = capturado[0]

        capturar("SA", lambda: sa_mod.simulated_annealing(inst, T0=1.0, alpha=0.5, iter_por_temp=1, T_min=0.5, seed=s))
        capturar("TS", lambda: ts_mod.busca_tabu(inst, max_iter=1, tam_vizinhanca=2, tenure=2, seed=s))
        capturar("AG-Orig", lambda: ag_mod.algoritmo_genetico(inst, tam_pop=4, geracoes=1, taxa_mutacao=0.25, elitismo=1, seed=s))
        for cx in ["ox", "pmx", "pox"]:
            capturar(
                f"GA-{cx.upper()}",
                lambda cx_local=cx: ag_cx_mod.algoritmo_genetico_cx(
                    inst, tam_pop=4, geracoes=1, taxa_mutacao=0.25, elitismo=1, seed=s, crossover=cx_local
                ),
            )

        ref = primeiras["SA"]
        for nome_alg, sol_cap in primeiras.items():
            if sol_cap != ref:
                return False, f"Solução inicial divergente em seed={s} entre SA e {nome_alg}"

    return True, f"Idêntica elemento a elemento (`perm` e `aloc`) em SA, TS, AG-Orig e GA-{{OX,PMX,POX}} nas seeds testadas {seeds_teste}"


def gerar_auditoria_seeds(
    outdir: Path,
    pasta_instancias: Path,
    instancias_info: Dict[str, Tuple[InstanciaRCPSP, Path, str]],
    instancias: List[str],
    registros: Dict[Tuple[str, str, str, str, str, int], RegistroExecucao],
    grid_configs: List[ConfigExperimento],
    melhores_cfg: Dict[Tuple[str, str], ConfigExperimento],
    configs_padrao: Dict[str, ConfigExperimento],
    seeds_grid: List[int],
    seeds_validacao: List[int],
    orcamento: int,
) -> Tuple[Path, bool]:
    todos_regs = [
        r for r in registros.values() if r.instancia in set(instancias)
    ]

    # 1) Faixas de seeds disjuntas
    inter = set(seeds_grid) & set(seeds_validacao)
    ok_disjuntas = len(inter) == 0 and len(seeds_grid) == len(set(seeds_grid)) and len(seeds_validacao) == len(set(seeds_validacao))
    det_disjuntas = (
        f"Grid: `{seeds_grid[0]}..{seeds_grid[-1]}` ({len(seeds_grid)} seeds) | "
        f"Validação: `{seeds_validacao[0]}..{seeds_validacao[-1]}` ({len(seeds_validacao)} seeds) | "
        f"Interseção: `{sorted(inter)}`"
    )

    # 2) Conjunto exato de seeds por (instância x configuração) sem repetição
    caminho_csv = outdir / "resultados.csv"
    sep_arq = detectar_separador_arquivo(caminho_csv, ",")
    contagem_bruta: Dict[Tuple[str, str, str, str, str], List[int]] = {}
    with caminho_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter=sep_arq):
            if row["instancia"] not in set(instancias):
                continue
            k = (
                row["instancia"],
                row["fase"],
                row["rotulo"],
                row["tipo_config"],
                row["config_id"],
            )
            contagem_bruta.setdefault(k, []).append(int(row["seed"]))

    esperado_grid = sorted(seeds_grid)
    esperado_val = sorted(seeds_validacao)
    erros_cobertura: List[str] = []
    n_grupos_grid = 0
    n_grupos_val = 0

    for nome_inst in instancias:
        for cfg in grid_configs:
            k = (nome_inst, "grid", cfg.rotulo, "grid", cfg.config_id)
            obtidas = contagem_bruta.get(k, [])
            n_grupos_grid += 1
            if sorted(obtidas) != esperado_grid:
                erros_cobertura.append(f"Grid {k}: obtidas {len(obtidas)} seeds")
        for rot in ROTULOS_ORDEM:
            for tipo_cfg, cfg in [
                ("melhor_grid", melhores_cfg[(nome_inst, rot)]),
                ("padrao", configs_padrao[rot]),
            ]:
                k = (nome_inst, "validacao", rot, tipo_cfg, cfg.config_id)
                obtidas = contagem_bruta.get(k, [])
                n_grupos_val += 1
                if sorted(obtidas) != esperado_val:
                    erros_cobertura.append(f"Validação {k}: obtidas {len(obtidas)} seeds")

    ok_cobertura = len(erros_cobertura) == 0
    det_cobertura = (
        f"{n_grupos_grid} grupos `(instância × config)` no grid com exatamente {len(seeds_grid)} seeds únicas cada; "
        f"{n_grupos_val} grupos `(instância × config)` na validação com exatamente {len(seeds_validacao)} seeds únicas cada. "
        + ("Zero faltas ou duplicatas." if ok_cobertura else f"Erros: {erros_cobertura[:5]}")
    )

    # 3) Hash único da instância em todas as linhas
    erros_hash: List[str] = []
    resumo_hashes: List[str] = []
    for nome_inst in instancias:
        inst, _, h_esp = instancias_info[nome_inst]
        hashes_csv = {r.instancia_hash for r in todos_regs if r.instancia == nome_inst}
        spec = INSTANCIAS_SPECS[nome_inst]
        # Reconfere determinismo do gerador com sua seed fixa (42 ou 100)
        inst_regerada = carregar_instancia_txt(instancias_info[nome_inst][1])
        h_regerada = hash_instancia(inst_regerada)
        if hashes_csv != {h_esp} or h_regerada != h_esp:
            erros_hash.append(
                f"{nome_inst}: hashes_csv={hashes_csv}, esperado={h_esp}, regerada={h_regerada}"
            )
        resumo_hashes.append(
            f"`{nome_inst}` (seed gerador={spec['seed']}): `{h_esp}` em 100% das linhas"
        )
    ok_hash = len(erros_hash) == 0
    det_hash = " | ".join(resumo_hashes) if ok_hash else "; ".join(erros_hash)

    # 4) SA, TS e AG partem da MESMA solução inicial para a mesma seed
    por_inst_seed: Dict[Tuple[str, int], List[float]] = {}
    for r in todos_regs:
        por_inst_seed.setdefault((r.instancia, r.seed), []).append(r.custo_inicial)

    divergencias_ini_csv = 0
    for (nome_inst, s), vals in por_inst_seed.items():
        if max(vals) - min(vals) > 1e-6:
            divergencias_ini_csv += 1

    amostra_seeds = [seeds_grid[0], seeds_validacao[0]]
    ok_ativa_all = True
    msgs_ativa: List[str] = []
    for nome_inst in instancias:
        ok_a, msg_a = verificar_solucao_inicial_ativa(
            instancias_info[nome_inst][0], amostra_seeds
        )
        ok_ativa_all = ok_ativa_all and ok_a
        msgs_ativa.append(f"`{nome_inst}`: {msg_a}")

    ok_inicial = (divergencias_ini_csv == 0) and ok_ativa_all
    det_inicial = (
        f"`custo_inicial` idêntico entre SA, TS e AG em todos os {len(por_inst_seed)} pares `(instância, seed)` do CSV "
        f"(divergências={divergencias_ini_csv}); verificação ativa de `(perm, aloc)`: "
        + "; ".join(msgs_ativa)
    )

    # 5) Reprodutibilidade (mesma seed duas vezes -> mesma solução e custo)
    seed_repro = seeds_validacao[0]
    ok_repro = True
    testes_repro = 0
    erros_repro: List[str] = []
    for nome_inst in instancias:
        inst = instancias_info[nome_inst][0]
        for rot in ROTULOS_ORDEM:
            cfg = melhores_cfg[(nome_inst, rot)]
            sol1, c1 = chamar_algoritmo(inst, cfg, seed=seed_repro)
            sol2, c2 = chamar_algoritmo(inst, cfg, seed=seed_repro)
            testes_repro += 1
            if sol1 != sol2 or not math.isclose(c1, c2, rel_tol=0.0, abs_tol=1e-12):
                ok_repro = False
                erros_repro.append(f"{nome_inst}/{rot}/seed={seed_repro}")
    det_repro = (
        f"{testes_repro}/{testes_repro} pares de reexecuções com `seed={seed_repro}` "
        f"(todos os 5 rótulos × {len(instancias)} instância(s)) devolveram `perm`, `aloc` e `custo` bit a bit idênticos."
        if ok_repro
        else f"Falhas de reprodutibilidade: {erros_repro}"
    )

    # 6) Equivalência AG-OX novo x algoritmo_genetico original + 20.000 crossovers
    res_cx = ag_cx_mod.executar_testes_crossovers(
        n_cruzamentos=20_000, pasta_instancias=pasta_instancias
    )
    ok_equiv = bool(res_cx["ok"])
    det_equiv = (
        f"20.000 cruzamentos válidos por operador (`{res_cx['cruzamentos_por_operador']}`) "
        f"e equivalência exata (solução e custo) entre `algoritmo_genetico_cx(..., crossover='ox')` "
        f"e `algoritmo_genetico` original nas seeds `0..4` em `principal` e `especializada` "
        f"({len(res_cx['equivalencia_ox_seeds_0_4'])}/{len(res_cx['equivalencia_ox_seeds_0_4'])} idênticos)."
    )

    # 7) Número de avaliações dentro de [-10%, +5%] de B para todas as execuções
    lim_inf = 0.90 * orcamento
    lim_sup = 1.05 * orcamento
    fora_orcamento = [
        r for r in todos_regs if not (lim_inf <= r.n_avaliacoes <= lim_sup)
    ]
    avals_todos = [r.n_avaliacoes for r in todos_regs]
    min_av = min(avals_todos)
    max_av = max(avals_todos)
    ok_orc = len(fora_orcamento) == 0
    det_orc = (
        f"Orçamento $B = {orcamento}$, faixa permitida $[{int(lim_inf)}, {int(lim_sup)}]$ ($-10\\%$ a $+5\\%$). "
        f"Observado nas {len(todos_regs)} execuções: mín = `{min_av}` ({(min_av - orcamento) / orcamento * 100:+.2f}%), "
        f"máx = `{max_av}` ({(max_av - orcamento) / orcamento * 100:+.2f}%), fora da faixa = `{len(fora_orcamento)}`."
    )

    itens = [
        ("Faixas de seeds disjuntas (grid vs. validação)", ok_disjuntas, det_disjuntas),
        ("Cobertura exata de seeds por (instância × configuração), sem repetição", ok_cobertura, det_cobertura),
        ("Hash único e determinístico da instância em todas as linhas", ok_hash, det_hash),
        ("Mesma solução inicial em SA, TS e AG para a mesma seed", ok_inicial, det_inicial),
        ("Reprodutibilidade (mesma seed duas vezes → mesma solução e custo)", ok_repro, det_repro),
        ("Equivalência AG-OX novo × `algoritmo_genetico` original e validade de crossovers", ok_equiv, det_equiv),
        ("Número de avaliações dentro de ±5% / −10% de B em todas as execuções", ok_orc, det_orc),
    ]

    tudo_ok = all(ok for _, ok, _ in itens)
    linhas_md = [
        "# Auditoria de Seeds, Orçamento e Reprodutibilidade",
        "",
        f"- **Status global:** {'✅ APROVADO' if tudo_ok else '❌ FALHOU'}",
        f"- **Total de execuções auditadas:** `{len(todos_regs)}`",
        f"- **Orçamento alvo ($B$):** `{orcamento}` avaliações",
        "",
        "| # | Critério Auditado | Status | Evidência / Detalhes |",
        "| :-: | :--- | :-: | :--- |",
    ]
    for idx, (titulo, ok, det) in enumerate(itens, start=1):
        icone = "✅" if ok else "❌"
        linhas_md.append(f"| {idx} | {titulo} | {icone} | {det} |")

    linhas_md.append("")
    linhas_md.append("## Resumo de Avaliações por Algoritmo")
    linhas_md.append("")
    linhas_md.append("| Rótulo | Execuções | Avaliações (mín) | Avaliações (média) | Avaliações (máx) | Desvio vs. B (mín / máx) |")
    linhas_md.append("| :--- | :-: | :-: | :-: | :-: | :-: |")
    for rot in ROTULOS_ORDEM:
        av_rot = [r.n_avaliacoes for r in todos_regs if r.rotulo == rot]
        if not av_rot:
            continue
        rmin, rmed, rmax = min(av_rot), statistics.mean(av_rot), max(av_rot)
        dmin = (rmin - orcamento) / orcamento * 100.0
        dmax = (rmax - orcamento) / orcamento * 100.0
        linhas_md.append(
            f"| {rot} | {len(av_rot)} | {rmin} | {rmed:.1f} | {rmax} | {dmin:+.2f}% / {dmax:+.2f}% |"
        )

    caminho_md = outdir / "auditoria_seeds.md"
    caminho_md.write_text("\n".join(linhas_md) + "\n", encoding="utf-8")
    return caminho_md, tudo_ok


def executar_benchmark_tabela3(outdir: Path, n_execucoes: int = 5) -> Path:
    """Executa o cenário de validação da Tabela 3 (3 tarefas, 2 equipes, ótimo = 58.00)."""
    pasta_inst = outdir / "instancias"
    pasta_inst.mkdir(parents=True, exist_ok=True)
    inst_val, arq_val = criar_instancia_tabela3(pasta_saida=str(pasta_inst))

    algoritmos = {
        "Simulated Annealing (SA)": lambda s: sa_mod.simulated_annealing(inst_val, seed=s),
        "Busca Tabu (TS)": lambda s: ts_mod.busca_tabu(inst_val, seed=s),
        "Algoritmo Genético (GA-OX)": lambda s: ag_cx_mod.algoritmo_genetico_cx(inst_val, seed=s, crossover="ox"),
        "Algoritmo Genético (GA-PMX)": lambda s: ag_cx_mod.algoritmo_genetico_cx(inst_val, seed=s, crossover="pmx"),
        "Algoritmo Genético (GA-POX)": lambda s: ag_cx_mod.algoritmo_genetico_cx(inst_val, seed=s, crossover="pox"),
    }

    print(f"\n{'=' * 80}")
    print(
        f"CENÁRIO: Validação Tabela 3 ({len(inst_val.tarefas)} tarefas, "
        f"{inst_val.num_equipes} equipes | ótimo conhecido = 58.00)"
    )
    print(f"Base salva em: {arq_val} | Execuções por algoritmo: {n_execucoes}")
    print(f"{'=' * 80}")
    print(
        f"{'Algoritmo':<30} | {'Melhor':>10} | {'Média':>10} | {'Desvio':>8} | {'Tempo (s)':>9}"
    )
    print("-" * 80)

    for nome, func in algoritmos.items():
        custos = []
        tempos = []
        melhor_sol = None
        melhor = float("inf")

        for run in range(n_execucoes):
            t0 = time.perf_counter()
            sol, custo = func(run)
            tempos.append(time.perf_counter() - t0)
            validar_solucao_factivel(inst_val, sol)
            assert math.isclose(custo, _ORIG_AVALIAR(inst_val, sol), rel_tol=1e-12, abs_tol=1e-9)
            custos.append(custo)

            if custo < melhor:
                melhor = custo
                melhor_sol = sol

        media = statistics.mean(custos)
        desvio = statistics.stdev(custos) if len(custos) > 1 else 0.0
        tempo_med = statistics.mean(tempos)
        print(
            f"{nome:<30} | {melhor:10.2f} | {media:10.2f} | {desvio:8.2f} | {tempo_med:9.4f}"
        )

        if melhor_sol is not None:
            salvar_alocacao_txt(arq_val, nome, inst_val, melhor_sol, melhor)

    return arq_val


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Programa principal: comparação de metaheurísticas a orçamento fixo (Projeto-HM / SBPO)."
    )
    parser.add_argument(
        "--orcamento",
        type=int,
        default=18000,
        help="Orçamento fixo B de avaliações da função objetivo (padrão: 18000).",
    )
    parser.add_argument(
        "--seeds-grid",
        type=str,
        default=None,
        help="Faixa/lista de seeds para o grid (padrão: '0-9', ou '0-2' com --rapido).",
    )
    parser.add_argument(
        "--seeds-validacao",
        type=str,
        default=None,
        help="Faixa/lista de seeds reservadas para validação (padrão: '1000-1029', ou '1000-1004' com --rapido).",
    )
    parser.add_argument(
        "--instancias",
        type=str,
        default="principal,especializada",
        help="Lista de instâncias separadas por vírgula (padrão: 'principal,especializada').",
    )
    parser.add_argument(
        "--fase",
        choices=["grid", "validacao", "relatorio", "tudo"],
        default=None,
        help="Fase do pipeline a executar (padrão: 'tudo').",
    )
    parser.add_argument(
        "--limite-tempo",
        type=float,
        default=None,
        help="Tempo máximo em segundos para esta invocação (permite execução retomável em blocos).",
    )
    parser.add_argument(
        "--rapido",
        action="store_true",
        help="Executa grid reduzido com poucas seeds para teste de fumaça do pipeline.",
    )
    parser.add_argument(
        "--sep",
        type=str,
        default=",",
        help="Separador de colunas dos CSVs (padrão: ','; use ';' para Excel pt-BR).",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=None,
        help="Pasta de saída (padrão: experimentos/resultados, ou experimentos/resultados_rapido com --rapido).",
    )
    parser.add_argument(
        "--tabela3",
        action="store_true",
        help="Executa o cenário de validação da Tabela 3 (3 tarefas, 2 equipes, ótimo = 58.00).",
    )
    parser.add_argument(
        "--testar-crossovers",
        action="store_true",
        help="Executa a bateria de testes dos crossovers (20.000 cruzamentos + equivalência OX).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    t_inicio = time.perf_counter()
    args = parse_args(argv)

    if args.outdir is not None:
        outdir = Path(args.outdir)
    else:
        outdir = EXP_DIR / ("resultados_rapido" if args.rapido else "resultados")

    if args.testar_crossovers:
        res = ag_cx_mod.executar_testes_crossovers(
            n_cruzamentos=20_000, pasta_instancias=outdir / "instancias"
        )
        print("[OK] Testes de crossovers concluídos com sucesso:")
        print("  Cruzamentos válidos por operador:", res["cruzamentos_por_operador"])
        for item in res["equivalencia_ox_seeds_0_4"]:
            print(
                f"  Equivalência OX ({item['instancia']}, seed={item['seed']}): "
                f"custo={item['custo']:.2f} | idêntico={item['identico']}"
            )
        if args.fase is None and not args.tabela3:
            return

    if args.tabela3:
        executar_benchmark_tabela3(outdir=outdir)
        if args.fase is None:
            return

    fase = args.fase if args.fase is not None else "tudo"

    if len(args.sep) != 1:
        raise ValueError(f"--sep deve ser um único caractere, recebido: {args.sep!r}")

    seeds_grid_spec = args.seeds_grid if args.seeds_grid is not None else ("0-2" if args.rapido else "0-9")
    seeds_val_spec = (
        args.seeds_validacao
        if args.seeds_validacao is not None
        else ("1000-1004" if args.rapido else "1000-1029")
    )

    seeds_grid = parse_seeds(seeds_grid_spec)
    seeds_validacao = parse_seeds(seeds_val_spec)
    inter = set(seeds_grid) & set(seeds_validacao)
    if inter:
        raise SystemExit(
            f"ERRO CRÍTICO: As seeds de grid e validação se sobrepõem! Interseção: {sorted(inter)}"
        )

    instancias = [x.strip() for x in args.instancias.split(",") if x.strip()]
    if not instancias:
        raise ValueError("Nenhuma instância informada em --instancias.")

    pasta_instancias = outdir / "instancias"
    instancias_info = obter_ou_criar_instancias(pasta_instancias, instancias)

    caminho_resultados = outdir / "resultados.csv"
    exigir_mesmo_sep = fase in ("grid", "validacao", "tudo")
    registros = carregar_resultados_existentes(
        caminho_resultados, sep_esperado=args.sep, exigir_mesmo_sep=exigir_mesmo_sep
    )

    grid_configs = construir_grid(orcamento=args.orcamento, rapido=args.rapido)
    configs_padrao = construir_configs_padrao()

    print(
        f"=== Experimento Projeto-HM | modo={'RAPIDO' if args.rapido else 'COMPLETO'} "
        f"| fase={fase} | B={args.orcamento} | outdir={outdir} ==="
    )
    print(
        f"Instâncias: {instancias} | Configs Grid: {len(grid_configs)} | "
        f"Seeds Grid: {len(seeds_grid)} ({seeds_grid[0]}..{seeds_grid[-1]}) | "
        f"Seeds Validação: {len(seeds_validacao)} ({seeds_validacao[0]}..{seeds_validacao[-1]})"
    )

    # FASE 1: GRID
    if fase in ("grid", "tudo"):
        total_grid = len(instancias) * len(grid_configs) * len(seeds_grid)
        pendentes_grid = []
        for nome_inst in instancias:
            inst, _, inst_hash = instancias_info[nome_inst]
            for cfg in grid_configs:
                for s in seeds_grid:
                    chave = (nome_inst, "grid", cfg.rotulo, "grid", cfg.config_id, s)
                    if chave not in registros:
                        pendentes_grid.append(
                            (nome_inst, inst_hash, inst, "grid", cfg, s, False)
                        )

        concluiu_grid = rodar_lote_execucoes(
            caminho_csv=caminho_resultados,
            sep=args.sep,
            registros_existentes=registros,
            tarefas_pendentes=pendentes_grid,
            t_inicio_global=t_inicio,
            limite_tempo=args.limite_tempo,
            nome_etapa="GRID",
            total_etapa=total_grid,
        )
        if not concluiu_grid:
            print("STATUS: INCOMPLETO (retome executando o mesmo comando)")
            return

        resumo_linhas, _ = resumir_grid_e_selecionar_melhores(
            registros=registros,
            instancias=instancias,
            grid_configs=grid_configs,
            seeds_grid=seeds_grid,
            rapido=args.rapido,
        )
        salvar_tabelas_grid(outdir=outdir, sep=args.sep, resumo_linhas=resumo_linhas)
        print(f"[GRID] Tabelas salvas em {outdir / 'resumo_grid.csv'} e {outdir / 'melhores_do_grid.csv'}.")

    # Seleciona melhores do grid (necessário para validação e relatório)
    if fase in ("validacao", "relatorio", "tudo"):
        resumo_linhas, melhores_cfg = resumir_grid_e_selecionar_melhores(
            registros=registros,
            instancias=instancias,
            grid_configs=grid_configs,
            seeds_grid=seeds_grid,
            rapido=args.rapido,
        )
        salvar_tabelas_grid(outdir=outdir, sep=args.sep, resumo_linhas=resumo_linhas)

    # FASE 2: VALIDAÇÃO
    if fase in ("validacao", "tudo"):
        total_val = len(instancias) * (len(ROTULOS_ORDEM) * 2) * len(seeds_validacao)
        pendentes_val = []
        for nome_inst in instancias:
            inst, _, inst_hash = instancias_info[nome_inst]
            for tipo_cfg in ["melhor_grid", "padrao"]:
                for rot in ROTULOS_ORDEM:
                    cfg = (
                        melhores_cfg[(nome_inst, rot)]
                        if tipo_cfg == "melhor_grid"
                        else configs_padrao[rot]
                    )
                    for s in seeds_validacao:
                        chave = (
                            nome_inst,
                            "validacao",
                            rot,
                            tipo_cfg,
                            cfg.config_id,
                            s,
                        )
                        if chave not in registros:
                            pendentes_val.append(
                                (nome_inst, inst_hash, inst, "validacao", cfg, s, True)
                            )

        concluiu_val = rodar_lote_execucoes(
            caminho_csv=caminho_resultados,
            sep=args.sep,
            registros_existentes=registros,
            tarefas_pendentes=pendentes_val,
            t_inicio_global=t_inicio,
            limite_tempo=args.limite_tempo,
            nome_etapa="VALIDACAO",
            total_etapa=total_val,
        )
        if not concluiu_val:
            print("STATUS: INCOMPLETO (retome executando o mesmo comando)")
            return

    # FASE 3: RELATÓRIOS, AUDITORIA E DOCUMENTOS
    if fase in ("validacao", "relatorio", "tudo"):
        gerar_relatorios_validacao(
            outdir=outdir,
            sep=args.sep,
            registros=registros,
            instancias=instancias,
            melhores_cfg=melhores_cfg,
            configs_padrao=configs_padrao,
            seeds_validacao=seeds_validacao,
        )
        gerar_documentos_melhor_seed(
            outdir=outdir,
            sep=args.sep,
            instancias_info=instancias_info,
            instancias=instancias,
            registros=registros,
            melhores_cfg=melhores_cfg,
            seeds_validacao=seeds_validacao,
        )
        caminho_aud, ok_aud = gerar_auditoria_seeds(
            outdir=outdir,
            pasta_instancias=pasta_instancias,
            instancias_info=instancias_info,
            instancias=instancias,
            registros=registros,
            grid_configs=grid_configs,
            melhores_cfg=melhores_cfg,
            configs_padrao=configs_padrao,
            seeds_grid=seeds_grid,
            seeds_validacao=seeds_validacao,
            orcamento=args.orcamento,
        )
        print(
            f"[RELATORIO] Relatórios CSV, documentos .txt e auditoria ({caminho_aud.name}, ok={ok_aud}) gerados com sucesso."
        )
        if not ok_aud:
            raise SystemExit("ERRO: Auditoria de seeds reprovou algum critério. Verifique auditoria_seeds.md.")

    decorrido_total = time.perf_counter() - t_inicio
    print(f"STATUS: COMPLETO ({decorrido_total:.2f}s)")


if __name__ == "__main__":
    main()
