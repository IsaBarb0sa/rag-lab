# Relatório de Laboratório — Retrieval-Augmented Generation (RAG)

**Instituição:** Centro Universitário Presidente Antônio Carlos — UNIPAC Barbacena  
**Curso:** Ciência da Computação  
**Disciplina:** Inteligência Artificial  
**Professor:** Felipe Roncalli de Paula Carneiro  
**Aluna:** Isabella Cristine Campos Barbosa  
**Atividade:** Aula 12 — RAG

## 1. Execução do script

A atividade consistiu na implementação de uma arquitetura RAG utilizando Python e as bibliotecas NumPy e Requests, sem a utilização de frameworks de alto nível. O objetivo foi compreender as etapas de fragmentação de documentos, geração de embeddings, recuperação de contexto e geração de respostas fundamentadas em uma base de conhecimento corporativa fictícia.

### 1.1. Ambiente e configurações

| Recurso | Configuração |
|---|---|
| Linguagem | Python |
| IDE | PyCharm |
| Bibliotecas | NumPy e Requests |
| Servidor de inferência | Ollama |
| Modelo de embeddings | all-minilm |
| Modelo de linguagem final | qwen2.5:3b |
| Temperatura | 0.0 |
| Top-K | 3 |
| Tamanho inicial dos chunks | 180 caracteres |
| Sobreposição inicial | 40 caracteres |

### 1.2. Pergunta dentro do contexto

**Pergunta:** Qual o valor do auxílio home office e em quais dias a presença é obrigatória?

**Resposta obtida:** O valor do auxílio-home office mensal foi fixado em R$ 450,00 para custeio de internet e energia elétrica. A presença física no escritório é obrigatória apenas às terças e quintas-feiras.

O sistema recuperou os fragmentos necessários para responder corretamente às duas partes da pergunta.

![Execução do teste dentro do contexto](imagens/teste_dentro_contexto.png)

### 1.3. Pergunta fora do contexto

**Pergunta:** Qual é o valor do vale-refeição diário pago pela empresa?

**Resposta obtida:** Desculpe, não encontrei essa informação nos documentos oficiais.

Como o documento corporativo não apresenta informações sobre esse benefício, o modelo respeitou as restrições estabelecidas no prompt, evitando gerar uma resposta sem fundamentação.

![Execução do teste fora do contexto](imagens/teste_fora_contexto.png)

### 1.4. Dificuldades encontradas durante a implementação

Inicialmente, foi utilizado o modelo llama3.2:1b com Top-K igual a 2. O sistema não recuperou o fragmento que continha o valor correto do auxílio home office e o modelo informou incorretamente o valor de R$ 150,00.

Após aumentar o Top-K para 3 e reforçar as instruções do prompt, os fragmentos necessários foram recuperados, mas o modelo ainda não conseguiu formular a resposta corretamente.

A substituição do modelo pelo qwen2.5:3b permitiu obter respostas adequadas nos dois testes iniciais. Esses experimentos demonstraram a diferença entre falhas de recuperação (Retrieval Failure) e falhas de geração (Generation Failure).

A [transcrição completa da execução](../execucao_rag.txt) apresenta as perguntas, os fragmentos recuperados, os escores de similaridade e as respostas obtidas.

## 2. Desafio 1 — RAG ON vs. RAG OFF

**Pergunta:** Como funciona a solicitação de reembolso de equipamentos de TI na empresa?

### 2.1. RAG OFF

Sem acesso ao documento corporativo, o modelo apresentou um procedimento genérico, mencionando formulários, sistemas de gestão de TI, comprovantes de pagamento e etapas de aprovação.

Embora a resposta apresentasse um procedimento plausível, não foram informadas as regras específicas da TechCorp.

![Execução com RAG OFF](imagens/rag_off.png)

### 2.2. RAG ON

Com a recuperação e inclusão do contexto no prompt, o modelo informou corretamente que:

- A solicitação deve ser realizada pelo portal Serviços-TI;
- O prazo é até o dia 15 de cada mês;
- O funcionário deve anexar a nota fiscal em seu CPF.

![Execução com RAG ON](imagens/rag_on.png)

Na comparação final, foram utilizados chunks de 500 caracteres com sobreposição de 150 caracteres, permitindo preservar o procedimento completo em um dos fragmentos recuperados. O mesmo modelo de linguagem e a mesma temperatura foram mantidos nos dois modos.

### 2.3. Análise dos resultados

A memória paramétrica de um modelo de linguagem armazena padrões e conhecimentos adquiridos durante seu treinamento. Entretanto, esses conhecimentos não garantem acesso a informações privadas, atualizadas ou específicas de uma organização.

Sem o RAG, o modelo apresentou um procedimento genérico baseado em padrões conhecidos. Com o RAG, as informações corporativas foram recuperadas e inseridas no prompt, permitindo a geração de uma resposta fundamentada nas regras da empresa.

O experimento demonstrou a importância da injeção de contexto para reduzir respostas imprecisas e alucinações.

## 3. Desafio 2 — Sensibilidade ao tamanho dos chunks

**Pergunta:** O que acontece se o funcionário faltar no dia presencial?

Foram avaliadas duas configurações de fragmentação, mantendo o mesmo modelo de embeddings, modelo de linguagem, prompt e Top-K.

### 3.1. Chunk pequeno — 40 caracteres

- Tamanho: 40 caracteres.
- Sobreposição: 10 caracteres.
- Total de chunks: 24.
- Maior similaridade: 0,6141.

**Resposta obtida:** Desculpe, não encontrei essa informação nos documentos oficiais.

![Execução com chunks de 40 caracteres](imagens/chunk_40.png)

Os fragmentos recuperados mencionavam a presença obrigatória e o início da informação sobre ausências, mas não apresentavam a consequência da falta. Dessa forma, o modelo não recebeu contexto suficiente para responder à pergunta.

### 3.2. Chunk grande — 500 caracteres

- Tamanho: 500 caracteres.
- Sobreposição: 50 caracteres.
- Total de chunks: 2.
- Maior similaridade: 0,5213.

**Resposta obtida:** Ausências em dias presenciais obrigatórios sem justificativa médica resultam em desconto proporcional no banco de horas.

![Execução com chunks de 500 caracteres](imagens/chunk_500.png)

O fragmento recuperado continha a regra completa, incluindo a condição de ausência sem justificativa médica e sua respectiva consequência.

### 3.3. Comparação dos resultados

| Característica | Chunk pequeno | Chunk grande |
|---|---|---|
| Tamanho | 40 caracteres | 500 caracteres |
| Sobreposição | 10 caracteres | 50 caracteres |
| Total de chunks | 24 | 2 |
| Chunks recuperados | 3 | 2 |
| Maior similaridade | 0,6141 | 0,5213 |
| Recuperação da regra | Incompleta | Completa |
| Resultado | Falha de recuperação | Resposta correta |

A falha de recuperação (Retrieval Failure) ocorreu com os chunks de 40 caracteres, pois a fragmentação excessiva comprometeu a preservação do contexto.

Apesar de apresentar uma pontuação de similaridade superior, a configuração com chunks pequenos não recuperou todas as informações necessárias. Isso demonstra que uma pontuação elevada não garante que o fragmento contenha a resposta completa.

Chunks maiores preservam melhor o significado e as relações entre as informações. Entretanto, em bases de conhecimento maiores, podem reunir assuntos distintos em um mesmo vetor, provocando a diluição da similaridade vetorial.

Portanto, é necessário encontrar um equilíbrio entre a granularidade dos fragmentos e a preservação do contexto.

## 4. Cálculo manual da similaridade de cosseno

Dados os vetores:

$$u = [1,2]$$

$$v = [2,1]$$

A fórmula da similaridade de cosseno é:

$$\cos(\theta)=\frac{u\cdot v}{\|u\|\|v\|}$$

### Passo 1 — Produto escalar

$$u\cdot v=(1\times2)+(2\times1)=4$$

### Passo 2 — Norma do vetor u

$$\|u\|=\sqrt{1^2+2^2}=\sqrt{5}$$

### Passo 3 — Norma do vetor v

$$\|v\|=\sqrt{2^2+1^2}=\sqrt{5}$$

### Passo 4 — Aplicação da fórmula

$$\cos(\theta)=\frac{4}{\sqrt{5}\times\sqrt{5}}$$

$$\cos(\theta)=\frac{4}{5}=0,8$$

**Resultado:** A similaridade de cosseno entre os vetores é 0,8, indicando uma elevada proximidade entre suas direções.

## 5. Conclusão

A atividade permitiu compreender o funcionamento de uma arquitetura RAG e a importância de cada etapa para a qualidade das respostas geradas.

Os experimentos demonstraram que a inclusão de informações externas permite obter respostas mais precisas sobre dados corporativos, enquanto o tamanho dos chunks, a quantidade de fragmentos recuperados e a capacidade do modelo de linguagem influenciam diretamente o desempenho do sistema.

Também foi possível identificar, na prática, falhas de recuperação e geração, compreendendo que a recuperação de informações relevantes não garante, isoladamente, uma resposta correta.

## Referências

CARNEIRO, Felipe Roncalli de Paula. Aula 12 — RAG (Retrieval-Augmented Generation). Material didático da disciplina de Inteligência Artificial. UNIPAC Barbacena, 2026.

CARNEIRO, Felipe Roncalli de Paula. Atividade de Laboratório Prático: Construção e Avaliação de RAG do Zero. UNIPAC Barbacena, 2026.
