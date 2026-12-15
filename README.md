# Customer Analytics: segmentação e propensão para e-mail marketing

**Como sair do "mesmo e-mail para todo mundo": segmentação de 18.000 clientes e um score de propensão que indica quem deve receber cada campanha primeiro.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-4051B5)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

---

## Resumo

| | |
|---|---|
| **Contexto** | Case de processo seletivo para a vaga de *Customer Analytics & Insights Specialist*, com prazo de 48 horas |
| **Cliente da análise** | Gerente de marketing de uma empresa de varejo e e-commerce |
| **Base** | 18.000 clientes, 15 variáveis (compras, valor gasto, recência e engajamento com e-mail) |
| **Métodos** | Auditoria de qualidade dos dados, K-means, RFM, regressão logística e validação cruzada |
| **Entregas** | 3 notebooks, um script que refaz toda a análise, um dashboard interativo e uma apresentação para a diretoria |
| **Resultado** | A apresentação foi bem recebida e a empresa decidiu seguir com o estudo |

## 1. Contexto e ideia inicial

Recebi o case com uma lista de tarefas e 48 horas para entregar. Antes de abrir os dados, desenhei o plano: por onde começar, quais tarefas tinham mais peso, quais ferramentas usar e o que daria para deixar de fora se o tempo apertasse.

## 2. O problema de negócio

A empresa utilizava uma comunicação padronizada, enviando o mesmo e-mail para toda a base de clientes. Com o tempo, essa abordagem perdeu efetividade. Era necessário segmentar os clientes para tornar a comunicação mais relevante e direcionada, otimizando os custos e concentrando os esforços nos públicos com maior potencial de engajamento e resposta.

O trabalho foi pensado para o **gerente de marketing**: tudo precisava virar uma ação clara de campanha.

## 3. Dados

- **Fonte:** base fornecida pela empresa no case, com uma linha por cliente ([`data/customers_email_analytics.csv`](data/customers_email_analytics.csv)).
- **Tamanho:** 18.000 clientes e 15 colunas: cadastro, idade, gênero, região, pedidos, valor gasto, ticket médio, dias desde a última compra, categoria preferida, e-mails recebidos, abertos e clicados, resposta à última campanha e risco de churn.

### Qualidade dos dados

Na base não havia valores ausentes nem IDs duplicados. Os problemas estavam **na lógica dos dados**:

| Problema encontrado | Clientes | O que foi feito |
|---|---|---|
| Clientes sem nenhum pedido, mas com ticket médio e recência preenchidos | 687 (3,8%) | Criei a flag `never_purchased` e anulei os campos contraditórios. Esses clientes viraram um segmento próprio |
| Ticket médio informado diferente de gasto ÷ pedidos (até ±15%) | 16.236 | Recalculei o ticket médio e usei só a versão recalculada |
| Última compra anterior à data de cadastro | 559 (3,1%) | Sinalizei esses clientes com uma flag, sem excluir nenhum |
| `churn_risk` calculado direto da recência (até 90, até 180 e acima de 180 dias) | Toda a base | Mantive nos relatórios e **tirei do modelo**, porque traria vazamento de informação |

Todas as regras viraram `assert` no código e foram registradas num log de qualidade.

## 4. Abordagem

O projeto tem três notebooks, um para cada pergunta:

| Notebook | Pergunta | Técnicas |
|---|---|---|
| [`01_cleaning`](notebooks/01_cleaning.ipynb) | Dá para confiar nos dados? | Checagem de regras de negócio, flags, log1p, winsorização, faixas |
| [`02_segmentation`](notebooks/02_segmentation.ipynb) | Quais grupos de clientes existem? | Matriz de correlação, z-score, K-means, cotovelo, silhueta, estabilidade (ARI), comparação com RFM |
| [`03_propensity`](notebooks/03_propensity.ipynb) | Quem tem mais chance de responder? | Teste de razão de verossimilhança, regressão logística, odds ratios, AUC, lift por decil, calibração, validação cruzada |

### Decisões principais

1. **O estudo estatístico da base veio primeiro.** Antes de qualquer modelo, cada regra de negócio foi testada. Foi assim que apareceram os 687 clientes sem compra e o vazamento do `churn_risk`.
2. **Segmentação por recência, valor e engajamento.** Pedidos e valor gasto tinham correlação de 0,89, então mantive só o valor. As taxas de abertura e de clique viraram um único índice de engajamento.
3. **K = 5 grupos de compradores, mais o grupo dos que nunca compraram.** O K = 4 tinha silhueta um pouco maior (0,264 contra 0,240), mas o K = 5 é tão estável quanto (ARI de 0,966 em reamostragens de 80%) e separa melhor o grupo de alto valor.
4. **Regressão logística em vez de um modelo mais complexo.** Um gradient boosting chegou a AUC de 0,680, contra 0,674 da logística. Pela diferença mínima, escolhi o modelo que dá para explicar ao marketing.
5. **Dados demográficos ficaram fora do modelo.** O teste de razão de verossimilhança deu p = 0,96: depois de conhecer o comportamento, idade, gênero e região não acrescentam nada.

## 5. Resultados

### Seis segmentos, e um deles concentra metade da receita

![Participação de cada segmento nos clientes e na receita](images/segmentos_clientes_receita.png)

| Segmento | Clientes | % da receita | Resposta à última campanha |
|---|---:|---:|---:|
| Champions | 2.490 | 51,5% | 55,1% |
| Engaged Responders | 3.205 | 12,7% | 35,9% |
| Recent Buyers | 3.522 | 13,0% | 26,1% |
| Lapsing Customers | 4.623 | 19,3% | 21,9% |
| Low-Value Occasionals | 3.473 | 3,5% | 20,4% |
| Never Purchased | 687 | 0% | 18,9% |

A resposta à campanha **não entrou** na construção dos grupos. Mesmo assim, ela varia de 19% a 55% entre eles, o que indica que os segmentos capturam diferenças reais.

### O score indica quem deve receber o e-mail primeiro

![Taxa de resposta por decil do score](images/resposta_por_decil.png)

- **AUC de 0,68** no conjunto de teste e **0,674 ± 0,005** na validação cruzada com 5 folds.
- Os **10% com maior score respondem 65%** das vezes, 2,2 vezes a média de 29,8%.
- Os **20% com maior score concentram 37%** de todas as respostas.

### O que mais influencia a resposta

![Odds ratios do modelo](images/odds_ratios.png)

O valor gasto é o fator mais forte. A taxa de abertura vem em seguida. Quanto mais tempo desde a última compra, menor a chance de resposta. Esses números mostram associação, não causa.

### Recomendações para o marketing

1. **Proteger os Champions:** são 13,8% dos clientes e 51,5% da receita. Recompensar a fidelidade em vez de dar descontos para todos.
2. **Reconquistar os Lapsing Customers:** 19,3% da receita está em risco. Começar pelos 138 clientes desse grupo com score alto.
3. **Mandar e-mail pelo score, não para todos:** focar nos níveis de prioridade alta e média.
4. **Converter os Engaged Responders:** abrem 67% dos e-mails, mas gastam pouco. Testar kits e ofertas por categoria.
5. **Nutrir os Recent Buyers:** fluxo pós-compra e incentivo à segunda compra.
6. **Medir o impacto real:** usar um grupo de controle aleatório em toda campanha.

## 6. Dashboard

O dashboard é um arquivo HTML interativo, aberto direto no navegador e sem precisar de Power BI. Tem filtros e três abas: base de clientes, segmentos e clientes de alto potencial.

![Dashboard: visão da base de clientes](images/dashboard.png)
![Dashboard: segmentos por nível de prioridade](images/dashboard_segmentos.png)

**[Abrir o dashboard interativo](https://joellebachaalany.github.io/customer-analytics-email-marketing/dashboards/customer_dashboard.html)**

O arquivo é [`dashboards/customer_dashboard.html`](dashboards/customer_dashboard.html). Ele é gerado pelo script [`src/refresh_dashboard.py`](src/refresh_dashboard.py), que refaz toda a análise com uma nova base de clientes.

A apresentação para a diretoria está em [`docs/apresentacao_diretoria.pptx`](docs/apresentacao_diretoria.pptx).

## 7. Como rodar

```bash
git clone https://github.com/joellebachaalany/customer-analytics-email-marketing.git
cd customer-analytics-email-marketing
pip install -r requirements.txt

# Refazer a análise e o dashboard de uma vez
python src/refresh_dashboard.py

# Ou com uma nova base
python src/refresh_dashboard.py --input caminho/nova_base.csv --snapshot 2025-03-31

# Ou passo a passo, nos notebooks (rodar na ordem 01 → 02 → 03, a partir da pasta notebooks/)
jupyter notebook notebooks/
```

As tabelas geradas vão para `outputs/`, que não é versionada.

## 8. Limitações e próximos passos

- **O modelo prevê resposta ao e-mail, não compra.** A base não tem dados de compras futuras.
- **Associação não é causa.** Sem grupo de controle, não dá para provar que a campanha gerou a resposta.
- **Só uma campanha na base.** Os contadores de e-mail podem incluir o último envio, o que pede confirmação com a área de negócio.
- **Data de extração desconhecida.** Assumi 1º de novembro de 2024, o último cadastro da base.
- **Próximos passos:** confirmar as definições dos dados, rodar a próxima campanha com grupo de controle e ligar o dashboard a dados atualizados todo mês. Em produção, o melhor é congelar o modelo e só aplicá-lo às novas bases, para que os resultados possam ser comparados ao longo do tempo.

## Estrutura do repositório

```
customer-analytics-email-marketing/
├── README.md
├── notebooks/        # 01 limpeza → 02 segmentação → 03 propensão
├── src/              # script de atualização + template do dashboard
├── data/             # base do case (18.000 clientes)
├── dashboards/       # dashboard HTML interativo
├── images/           # gráficos deste README
├── docs/             # apresentação para a diretoria
└── requirements.txt
```
