from search import search_prompt


def main() -> None:
    print("Chat iniciado. Digite sua pergunta (ou 'sair' para encerrar).\n")
    while True:
        try:
            pergunta = input("PERGUNTA: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not pergunta:
            continue
        if pergunta.lower() in {"sair", "exit", "quit"}:
            break

        try:
            resposta = search_prompt(pergunta)
        except Exception as exc:
            print(f"ERRO: {exc}\n")
            continue

        print(f"RESPOSTA: {resposta}\n")


if __name__ == "__main__":
    main()
