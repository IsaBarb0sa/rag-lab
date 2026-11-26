
import numpy as np
import requests

# Base de conhecimento corporativa
CORPUS_DOCUMENTO = """
A política de trabalho remoto da empresa TechCorp foi atualizada em outubro de 2026.
Os colaboradores do departamento de Engenharia de Software podem trabalhar em regime presencial flexível,
sendo obrigatória a presença física no escritório apenas às terças e quintas-feiras.
O auxílio-home office mensal foi fixado no valor de R$ 450,00 para custeio de internet e energia elétrica.
Para solicitar reembolso de equipamentos como monitores e cadeiras ergonômicas, o funcionário deve
abrir um chamado no portal 'Serviços-TI' até o dia 15 de cada mês, anexando a nota fiscal em seu CPF.
Ausências em dias presenciais obrigatórios sem justificativa médica resultam em desconto proporcional
no banco de horas.
"""


def criar_chunks(
    texto: str,
    tamanho_chunk: int = 150,
    overlap: int = 30
) -> list[str]:

    chunks = []
    inicio = 0
    tamanho_texto = len(texto)

    while inicio < tamanho_texto:
        fim = inicio + tamanho_chunk
        chunk = texto[inicio:fim].strip()

        if chunk:
            chunks.append(chunk)

        inicio += tamanho_chunk - overlap

    return chunks

def obter_embedding_ollama(
    texto: str,
    modelo: str = "all-minilm"
) -> np.ndarray:

    url = "http://localhost:11434/api/embeddings"

    payload = {
        "model": modelo,
        "prompt": texto
    }

    try:
        response = requests.post(
            url,
            json=payload,
            timeout=60
        )

        response.raise_for_status()

        return np.array(
            response.json()["embedding"],
            dtype=np.float32
        )

    except requests.RequestException as erro:
        raise RuntimeError(
            f"Erro ao gerar embedding: {erro}"
        ) from erro

def similaridade_cosseno(
    vetor_a: np.ndarray,
    vetor_b: np.ndarray
) -> float:

    dot_product = np.dot(vetor_a, vetor_b)

    norma_a = np.linalg.norm(vetor_a)
    norma_b = np.linalg.norm(vetor_b)

    if norma_a == 0 or norma_b == 0:
        return 0.0

    return float(
        dot_product / (norma_a * norma_b)
    )

def buscar_contexto_relevante(
    query: str,
    chunks: list[str],
    top_k: int = 2
) -> list[tuple[str, float]]:

    vetor_query = obter_embedding_ollama(query)
    resultados = []

    for chunk in chunks:
        vetor_chunk = obter_embedding_ollama(chunk)

        score = similaridade_cosseno(
            vetor_query,
            vetor_chunk
        )

        resultados.append((chunk, score))

    resultados.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return resultados[:top_k]

def construir_prompt_aumentado(
    pergunta: str,
    contextos_recuperados: list[str]
) -> str:

    bloco_contexto = "\n\n".join([
        f"[DOCUMENTO {i + 1}]:\n{ctx}"
        for i, ctx in enumerate(contextos_recuperados)
    ])

    return f"""
Você é um assistente corporativo.
Responda em português do Brasil.

REGRAS OBRIGATÓRIAS:
1. Utilize somente as informações do contexto.
2. Nunca invente valores, datas ou regras.
3. Responda todas as partes da pergunta quando
   existirem informações suficientes.
4. Se apenas parte da resposta estiver disponível,
   informe essa parte e indique o que não encontrou.
5. Se nenhuma informação responder à pergunta,
   responda exclusivamente:
   "Desculpe, não encontrei essa informação nos documentos oficiais."
6. Não acrescente informações externas ao contexto.
7. Inclua somente fatos que respondam à pergunta.

CONTEXTO:
{bloco_contexto}

PERGUNTA:
{pergunta}

Se a pergunta for sobre um procedimento, informe o canal, o prazo e os
documentos exigidos, incluindo em nome de quem devem estar, quando esses
detalhes constarem no contexto.

RESPOSTA:
"""

def gerar_resposta_llm(
    prompt: str,
    modelo_llm: str = "qwen2.5:3b"
) -> str:

    url = "http://localhost:11434/api/generate"

    payload = {
        "model": modelo_llm,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.0
        }
    }

    try:
        response = requests.post(
            url,
            json=payload,
            timeout=120
        )

        response.raise_for_status()

        return response.json()["response"]

    except requests.RequestException as erro:
        raise RuntimeError(
            f"Erro ao gerar resposta: {erro}"
        ) from erro

def executar_pipeline_rag(
    pergunta: str,
    chunks: list[str]
):

    print(f"PERGUNTA: {pergunta}")

    # 1. Recuperação (Retrieval)
    top_chunks = buscar_contexto_relevante(
        pergunta,
        chunks,
        top_k=3
    )

    print("\n[1. RETRIEVAL] Chunks mais relevantes:")

    textos_contexto = []

    for rank, (chunk, score) in enumerate(top_chunks, 1):

        print(f"\nRank {rank} - Score: {score:.4f}")
        print(chunk)

        textos_contexto.append(chunk)

    # 2. Aumento (Augmentation)
    prompt_final = construir_prompt_aumentado(
        pergunta,
        textos_contexto
    )

    # 3. Geração (Generation)
    resposta = gerar_resposta_llm(prompt_final)

    print("\n[2. GENERATION] Resposta final do RAG:")
    print(resposta)

if __name__ == "__main__":

    chunks_base = criar_chunks(
        CORPUS_DOCUMENTO,
        tamanho_chunk=180,
        overlap=40
    )

    print(f"Total de chunks gerados: {len(chunks_base)}")

    # Teste 1: Pergunta dentro do contexto
    executar_pipeline_rag(
        "Qual o valor do auxílio home office e em quais "
        "dias a presença é obrigatória?",
        chunks_base
    )

    # Teste 2: Pergunta fora do contexto
    executar_pipeline_rag(
        "Qual é o valor do vale-refeição diário pago "
        "pela empresa?",
        chunks_base
    )

    print("\nDesafio 1: RAG OFF vs. RAG ON")
    pergunta_reembolso = (
        "Como funciona a solicitação de reembolso de equipamentos de TI na empresa?"
    )

    print("\n[RAG OFF]")
    print(f"PERGUNTA: {pergunta_reembolso}")
    print(gerar_resposta_llm(pergunta_reembolso))

    print("\n[RAG ON | Tamanho: 500 caracteres | Sobreposição: 150]")
    chunks_reembolso = criar_chunks(CORPUS_DOCUMENTO, tamanho_chunk=500, overlap=150)
    executar_pipeline_rag(pergunta_reembolso, chunks_reembolso)

    print("\nDesafio 2: Tamanho dos chunks")
    pergunta_ausencia = "O que acontece se o funcionário faltar no dia presencial?"
    for tamanho_chunk, overlap in ((40, 10), (500, 50)):
        chunks = criar_chunks(CORPUS_DOCUMENTO, tamanho_chunk, overlap)
        print(
            f"\n[Tamanho: {tamanho_chunk} caracteres | "
            f"Sobreposição: {overlap} | Total: {len(chunks)}]"
        )
        executar_pipeline_rag(pergunta_ausencia, chunks)
