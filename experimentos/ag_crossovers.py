import sys

sys.dont_write_bytecode = True

import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from algoritmos.algoritmo_genetico import algoritmo_genetico
from gerador import carregar_instancia_txt, gerar_instancia_sintetica
from problema import (
    InstanciaRCPSP,
    Solucao,
    avaliar_solucao,
    gerar_solucao_inicial,
    gerar_vizinho,
)


def _crossover_ox(p1: List[int], p2: List[int], rng: random.Random) -> List[int]:
    """Order Crossover (OX): idêntico ao _crossover_ox do repositório."""
    n = len(p1)
    if n < 2:
        return p1[:]
    a, b = sorted(rng.sample(range(n), 2))
    filho = [-1] * n
    filho[a:b] = p1[a:b]
    usados = set(filho[a:b])
    restantes = [x for x in p2 if x not in usados]
    idx = 0
    for i in range(n):
        if filho[i] == -1:
            filho[i] = restantes[idx]
            idx += 1
    return filho


def _crossover_pmx(p1: List[int], p2: List[int], rng: random.Random) -> List[int]:
    """
    Partially Mapped Crossover (PMX):
    segmento [a, b) de p1, mapeamento p1 <-> p2 no segmento, resto vindo de p2.
    """
    n = len(p1)
    if n < 2:
        return p1[:]
    a, b = sorted(rng.sample(range(n), 2))
    filho = [-1] * n
    filho[a:b] = p1[a:b]
    mapa = {p1[k]: p2[k] for k in range(a, b) if p1[k] != p2[k]}
    for i in range(n):
        if i < a or i >= b:
            val = p2[i]
            while val in mapa:
                val = mapa[val]
            filho[i] = val
    return filho


def _crossover_pox(p1: List[int], p2: List[int], rng: random.Random) -> List[int]:
    """
    Position-Based / Precedence Operation Crossover (POX):
    sorteia subconjunto não-trivial de tarefas que mantém a posição em p1;
    as demais posições são preenchidas na ordem relativa de p2.
    """
    n = len(p1)
    if n < 2:
        return p1[:]
    mascara = [rng.random() < 0.5 for _ in range(n)]
    n_escolhidos = sum(mascara)
    if n_escolhidos == 0:
        mascara[rng.randrange(n)] = True
    elif n_escolhidos == n:
        mascara[rng.randrange(n)] = False
    escolhidos = {p1[i] for i in range(n) if mascara[i]}
    filho = [p1[i] if mascara[i] else -1 for i in range(n)]
    restantes = [x for x in p2 if x not in escolhidos]
    idx = 0
    for i in range(n):
        if filho[i] == -1:
            filho[i] = restantes[idx]
            idx += 1
    return filho


CROSSOVERS: Dict[str, Callable[[List[int], List[int], random.Random], List[int]]] = {
    "ox": _crossover_ox,
    "pmx": _crossover_pmx,
    "pox": _crossover_pox,
}


def algoritmo_genetico_cx(
    inst: InstanciaRCPSP,
    tam_pop: int = 120,
    geracoes: int = 149,
    taxa_mutacao: float = 0.50,
    elitismo: int = 2,
    seed: int = 0,
    crossover: str = "pox",
    k_torneio: int = 3,
) -> Tuple[Solucao, float]:
    """
    Cópia fiel do algoritmo_genetico do repositório com operador de crossover
    da permutação intercambiável ('ox', 'pmx', 'pox') e ordem idêntica de chamadas ao RNG.
    """
    cx_key = crossover.lower()
    if cx_key not in CROSSOVERS:
        raise ValueError(
            f"Crossover inválido: {crossover!r}. Opções válidas: {list(CROSSOVERS.keys())}"
        )
    fn_crossover = CROSSOVERS[cx_key]

    rng = random.Random(seed)
    populacao = [gerar_solucao_inicial(inst, rng) for _ in range(tam_pop)]
    custos = [avaliar_solucao(inst, ind) for ind in populacao]

    melhor_idx = min(range(tam_pop), key=lambda i: custos[i])
    melhor = populacao[melhor_idx]
    melhor_custo = custos[melhor_idx]

    def torneio(k: int = k_torneio) -> Solucao:
        cand = rng.sample(range(tam_pop), k)
        return populacao[min(cand, key=lambda i: custos[i])]

    for _ in range(geracoes):
        ordenados = sorted(range(tam_pop), key=lambda i: custos[i])
        nova_pop = [populacao[i] for i in ordenados[:elitismo]]

        while len(nova_pop) < tam_pop:
            pai1 = torneio()
            pai2 = torneio()

            filho_perm = fn_crossover(pai1[0], pai2[0], rng)
            filho_aloc = [
                pai1[1][i] if rng.random() < 0.5 else pai2[1][i]
                for i in range(len(inst.tarefas))
            ]
            filho = (filho_perm, filho_aloc)

            if rng.random() < taxa_mutacao:
                filho = gerar_vizinho(inst, filho, rng)

            nova_pop.append(filho)

        populacao = nova_pop
        custos = [avaliar_solucao(inst, ind) for ind in populacao]

        idx_gen = min(range(tam_pop), key=lambda i: custos[i])
        if custos[idx_gen] < melhor_custo:
            melhor = populacao[idx_gen]
            melhor_custo = custos[idx_gen]

    return melhor, melhor_custo


def _carregar_ou_gerar_instancia_teste(
    pasta_instancias: Path,
    n_tarefas: int,
    n_equipes: int,
    prob_capacidade: float,
    seed: int,
) -> InstanciaRCPSP:
    nome_arq = f"instancia_{n_tarefas}t_{n_equipes}e_seed{seed}.txt"
    caminho = pasta_instancias / nome_arq
    if caminho.exists():
        return carregar_instancia_txt(caminho)
    inst, _ = gerar_instancia_sintetica(
        n_tarefas=n_tarefas,
        n_equipes=n_equipes,
        prob_capacidade=prob_capacidade,
        seed=seed,
        pasta_saida=str(pasta_instancias),
        nome_arquivo=nome_arq,
    )
    return inst


def executar_testes_crossovers(
    n_cruzamentos: int = 20_000,
    pasta_instancias: Optional[Path] = None,
) -> dict:
    """
    Executa os testes obrigatórios da Tarefa 1:
    (a) n_cruzamentos (20.000) cruzamentos aleatórios por operador sempre devolvem permutação válida;
    (b) com crossover='ox', solução e custo são IDÊNTICOS ao algoritmo_genetico original para seeds 0 a 4.
    """
    if pasta_instancias is None:
        pasta_instancias = Path(__file__).resolve().parent / "resultados" / "instancias"

    rng_teste = random.Random(202501)
    tamanhos = [1, 2, 3, 5, 10, 42, 60]
    contagem_validos: Dict[str, int] = {}

    for nome_cx, fn_cx in CROSSOVERS.items():
        validos = 0
        for idx in range(n_cruzamentos):
            n = tamanhos[idx % len(tamanhos)]
            esperado = list(range(n))
            p1 = esperado[:]
            p2 = esperado[:]
            rng_teste.shuffle(p1)
            rng_teste.shuffle(p2)
            filho = fn_cx(p1, p2, rng_teste)
            if len(filho) != n or sorted(filho) != esperado:
                raise AssertionError(
                    f"Operador {nome_cx} gerou permutação inválida para n={n}: {filho}"
                )
            validos += 1
        contagem_validos[nome_cx] = validos

    inst_principal = _carregar_ou_gerar_instancia_teste(
        pasta_instancias, n_tarefas=42, n_equipes=6, prob_capacidade=1.0, seed=42
    )
    inst_especializada = _carregar_ou_gerar_instancia_teste(
        pasta_instancias, n_tarefas=60, n_equipes=8, prob_capacidade=0.65, seed=100
    )

    equivalencias = []
    for nome_inst, inst in [
        ("principal", inst_principal),
        ("especializada", inst_especializada),
    ]:
        for s in range(5):
            sol_orig, custo_orig = algoritmo_genetico(
                inst,
                tam_pop=60,
                geracoes=300,
                taxa_mutacao=0.25,
                elitismo=4,
                seed=s,
            )
            sol_novo, custo_novo = algoritmo_genetico_cx(
                inst,
                tam_pop=60,
                geracoes=300,
                taxa_mutacao=0.25,
                elitismo=4,
                seed=s,
                crossover="ox",
                k_torneio=3,
            )
            if sol_orig != sol_novo or custo_orig != custo_novo:
                raise AssertionError(
                    f"Divergência AG-OX vs original em {nome_inst} seed={s}: "
                    f"custo_orig={custo_orig}, custo_novo={custo_novo}"
                )
            equivalencias.append(
                {
                    "instancia": nome_inst,
                    "seed": s,
                    "custo": custo_orig,
                    "identico": True,
                }
            )

    return {
        "cruzamentos_por_operador": contagem_validos,
        "equivalencia_ox_seeds_0_4": equivalencias,
        "ok": True,
    }


if __name__ == "__main__":
    res = executar_testes_crossovers(20_000)
    print("[OK] Testes de crossovers concluídos com sucesso:")
    print("  Cruzamentos válidos por operador:", res["cruzamentos_por_operador"])
    for item in res["equivalencia_ox_seeds_0_4"]:
        print(
            f"  Equivalência OX ({item['instancia']}, seed={item['seed']}): "
            f"custo={item['custo']:.2f} | idêntico={item['identico']}"
        )
