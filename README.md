# RAG Lab

Projeto desenvolvido para a disciplina de Inteligência Artificial do curso de Ciência da Computação — UNIPAC Barbacena.

O projeto implementa uma arquitetura Retrieval-Augmented Generation (RAG) do zero, utilizando Python, NumPy, Requests e modelos de inteligência artificial executados localmente pelo Ollama.

## Funcionalidades

- Fragmentação de documentos com sobreposição;
- Geração de embeddings;
- Busca semântica por similaridade de cosseno;
- Construção de prompts aumentados;
- Geração de respostas fundamentadas em documentos;
- Comparação entre RAG ON e RAG OFF;
- Avaliação de diferentes tamanhos de chunks.

## Tecnologias

- Python
- NumPy
- Requests
- Ollama
- all-minilm
- qwen2.5:3b

## Como executar

Instale as dependências:

```bash
pip install -r requirements.txt
```

Instale os modelos no Ollama:

```bash
ollama pull all-minilm
ollama pull qwen2.5:3b
```

Com o Ollama em execução, execute o projeto:

```bash
python rag_lab.py
```

## Documentação

- [Relatório da atividade](docs/relatorio.md)
- [Resultados dos experimentos](docs/execucao_rag.txt)
