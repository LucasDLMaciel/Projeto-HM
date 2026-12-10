# Guia de Execução — Projeto-HM (Metaheurísticas com Hiperparâmetros Otimizados)

O programa principal é o **`main.py`** na raiz do repositório. Todos os algoritmos já vêm configurados com os **melhores hiperparâmetros** encontrados no grid search a orçamento fixo ($B = 18\,000$ avaliações), bastando escolher a instância que deseja rodar.

---

## Pré-requisitos

- **Python 3.10+** (testado em Python 3.12)
- Biblioteca **`scipy`** (utilizada no teste pareado de Wilcoxon):
  ```powershell
  pip install scipy
  ```

---

## 1. Como Rodar (`main.py`)

### Menu interativo (basta executar e escolher a instância)
```powershell
python main.py
```
O menu exibirá as opções:
- `[1] tabela3` — Validação Tabela 3 (3 tarefas, 2 equipes | ótimo = `58.00`)
- `[2] principal` — Cenário Principal do Artigo (42 tarefas, 6 equipes, $p_{\text{cap}} = 1{,}00$, seed `42`)
- `[3] especializada` — Cenário Especializado (60 tarefas, 8 equipes, $p_{\text{cap}} = 0{,}65$, seed `100`)
- `[4] todas` — Executa as três instâncias em sequência

### Seleção direta pelo terminal (sem menu)
```powershell
python main.py tabela3
python main.py principal
python main.py especializada
python main.py todas
```

Para cada instância escolhida, o `main.py` executa os **5 algoritmos** (`SA`, `TS`, `GA-OX`, `GA-PMX` e `GA-POX`) nas **30 seeds reservadas (`1000–1029`)** (~15–20 s por instância), imprime a tabela comparativa e os testes pareados de Wilcoxon + Holm no terminal, e grava os arquivos em `experimentos/resultados/`:
- `resumo_<instancia>.csv`: média, desvio, mediana, melhor (e seed), pior, tempo e avaliações;
- `testes_pareados_<instancia>.csv`: testes pareados de Wilcoxon com correção de Holm ($\alpha = 0{,}05$);
- `execucoes_<instancia>.csv`: log completo das 150 execuções (com `permutacao` e `alocacao`);
- `documento_<instancia>.txt`: cópia do `.txt` da instância com o cronograma detalhado da melhor seed de cada algoritmo (`salvar_alocacao_txt`).

---

## 2. Hiperparâmetros Padrão Otimizados

### Defaults nas funções (`algoritmos/` e `experimentos/ag_crossovers.py`)
- **Simulated Annealing** (`algoritmos/simulated_annealing.py`): `T0=100.0, alpha=0.95, iter_por_temp=133, T_min=0.1`
- **Busca Tabu** (`algoritmos/busca_tabu.py`): `max_iter=1200, tam_vizinhanca=15, tenure=25`
- **Algoritmo Genético** (`algoritmos/algoritmo_genetico.py`): `tam_pop=120, geracoes=149, taxa_mutacao=0.50, elitismo=2`
- **Algoritmo Genético com Crossovers** (`experimentos/ag_crossovers.py`): `tam_pop=120, geracoes=149, taxa_mutacao=0.50, elitismo=2, crossover="pox"`

### Hiperparâmetros específicos aplicados pelo `main.py` por instância

| Algoritmo | `principal` (42t, 6e) / `tabela3` | `especializada` (60t, 8e) |
| :--- | :--- | :--- |
| **SA** | `T0=100, alpha=0.95, iter_por_temp=133, T_min=0.1` | `T0=100, alpha=0.85, iter_por_temp=419, T_min=0.1` |
| **TS** | `max_iter=1200, tam_vizinhanca=15, tenure=25` | `max_iter=1200, tam_vizinhanca=15, tenure=15` |
| **GA-OX** | `tam_pop=120, geracoes=149, taxa_mutacao=0.50, elitismo=2` | `tam_pop=120, geracoes=149, taxa_mutacao=0.50, elitismo=4` |
| **GA-PMX** | `tam_pop=60, geracoes=299, taxa_mutacao=0.50, elitismo=2` *(tabela3: `pop=120, ger=149`)* | `tam_pop=120, geracoes=149, taxa_mutacao=0.50, elitismo=2` |
| **GA-POX** | `tam_pop=120, geracoes=149, taxa_mutacao=0.50, elitismo=4` *(tabela3: `elitismo=2`)* | `tam_pop=120, geracoes=149, taxa_mutacao=0.50, elitismo=2` |

---

## 3. Reprodução do Grid Search Completo (Opcional)

O script completo de busca em grade, validação e auditoria continua disponível separadamente em `experimentos/experimentos.py`:

```powershell
python experimentos/experimentos.py --rapido
python experimentos/experimentos.py --limite-tempo 240
python experimentos/ag_crossovers.py
```
