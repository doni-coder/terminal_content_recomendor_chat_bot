import uuid
import questionary
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from worker import build_graph


console = Console()
compiled_graph, checkpointer = build_graph()


def generate_chat_id():
    return str(uuid.uuid4())[:8]


def new_chat():
    console.print("\n📝 [bold cyan]Enter chat name:[/bold cyan] ", end="")
    chat_name = input()
    chat_id = generate_chat_id()

    collection = checkpointer.client["langgraph_memory"]["chats"]
    collection.insert_one({"thread_id": chat_id, "chat_name": chat_name})

    console.print(
        f"✅ [bold green]Chat created:[/bold green] "
        f"[yellow]{chat_name}[/yellow] "
        f"(ID: [bold]{chat_id}[/bold])"
    )
    return chat_id


def list_chats():
    collection = checkpointer.client["langgraph_memory"]["chats"]
    return list(collection.find({}))


def select_chat_with_arrow():
    chats = list_chats()

    if not chats:
        console.print("[bold red]❌ No chats found.[/bold red]")
        return None

    choices = [f"{c['chat_name']}" for c in chats]

    selected = questionary.select(
        "📂 Select previous chat:",
        choices=choices,
        pointer="->",
        style=questionary.Style(
            [
                ("question", "bold cyan"),
                ("pointer", "bold yellow"),
                ("selected", "bold yellow"),
                ("answer", "bold green"),
            ]
        ),
    ).ask()

    if not selected:
        return None

    return (
        selected.split("(")[-1]
        .replace(")", "")
        .replace("[bold cyan]", "")
        .replace("[/bold cyan]", "")
    )


def chat_loop(chat_id,platform,niche):
    console.print(
        Panel(
            f"💬 Chat started\n[bold]Chat ID:[/bold] {chat_id}\nType [bold red]exit[/bold red] to stop",
            border_style="cyan",
        )
    )

    while True:
        user_query = console.input("\n[bold blue]You:[/bold blue] ")

        if user_query.lower() == "exit":
            console.print("\n👋 [bold red]Chat ended[/bold red]\n")
            break

        initial_state = {
            "user_details": {
                "query": user_query,
                "neiche": niche,
                "platform": platform,
                "chat_id": chat_id,
            },
            "node_result": "",
            "result": "",
            "tool_call": False,
            "proceed": False,
        }

        thread = {"configurable": {"thread_id": chat_id}}

        stored_state = checkpointer.get(thread)
        input_state = (
            {"user_details": initial_state["user_details"]}
            if stored_state
            else initial_state
        )

        console.print("\n🤖 [bold green]Assistant:[/bold green] ", end="")

        for event, meta in compiled_graph.stream(
            input_state,
            config=thread,
            stream_mode="messages",
        ):
            if (
                hasattr(event, "content")
                and event.content
                and meta["langgraph_node"] in ["node_2", "node_3", "end_node"]
            ):
                console.print(event.content, end="", style="white")

        print()


def main():
    while True:
        console.clear()

        console.print(
            Panel(
                "🚀 [bold cyan]TERMINAL AI CHAT APP[/bold cyan]",
                border_style="cyan",
            )
        )

        choice = questionary.select(
            "Choose an option:",
            choices=[
                "🆕 New Chat",
                "📂 Resume Chat",
                "❌ Exit",
            ],
            pointer="->",
            style=questionary.Style(
                [
                    ("question", "bold"),
                    ("pointer", "bold cyan"),
                    ("selected", "bold cyan"),
                ]
            ),
        ).ask()

        if choice == "🆕 New Chat":
            chat_id = new_chat()
            platform = questionary.select(
                "Select platform:",
                choices=["YouTube", "Instagram", "LinkedIn", "Twitter"],
                pointer="->",
            ).ask()

            niche = questionary.text(
                "Enter your niche (e.g. education, fitness, finance):"
            ).ask()
            chat_loop(chat_id,platform,niche)

        elif choice == "📂 Resume Chat":
            chat_id = select_chat_with_arrow()
            platform = questionary.select(
                "Select platform:",
                choices=["YouTube", "Instagram", "LinkedIn", "Twitter"],
                pointer="->",
            ).ask()

            niche = questionary.text(
                "Enter your niche (e.g. education, fitness, finance):"
            ).ask()
            if chat_id:
                chat_loop(chat_id,platform,niche)

        elif choice == "❌ Exit":
            console.print("\n👋 [bold green]Goodbye![/bold green]")
            break


if __name__ == "__main__":
    main()
