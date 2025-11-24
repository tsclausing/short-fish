import marimo

__generated_with = "0.18.0"
app = marimo.App(width="medium")

with app.setup:
    import os
    from collections import Counter
    from dataclasses import dataclass, field
    from enum import Enum
    from random import shuffle, choice
    from textwrap import dedent
    from typing import List

    import logfire
    import marimo as mo
    from pydantic import BaseModel, Field
    from pydantic_ai import Agent, RunContext, format_as_xml, ModelMessage, ToolDefinition, capture_run_messages
    from pydantic_ai.exceptions import ModelRetry, UnexpectedModelBehavior
    from pydantic_ai.models.openai import OpenAIChatModel, ModelSettings
    from pydantic_graph import BaseNode, End, Graph, GraphRunContext
    from rich import print

    #os.environ['OTEL_EXPORTER_OTLP_TRACES_ENDPOINT'] = "http://localhost:4318/v1/traces"
    #logfire.configure(send_to_logfire=False, service_name="short-fish")
    #logfire.instrument_pydantic_ai()


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Short Fish

    A two-agent-player simplified game of [Go Fish](https://en.wikipedia.org/wiki/Go_Fish) with [Pydantic AI](https://ai.pydantic.dev/).

    Not an example of doing things _well_ as much as: **Playing with small models, Pydantic & co libraries, and related tooling.** Just for fun. An approach I hope is appropriate for the target audience, [AI Tinkerers Nashville, October 28, 2025](https://nashville.aitinkerers.org/connect/mu_fgRRJGzSu9c/presenters).

    _The name Short Fish is a hat tip to [Shortcat](https://www.youtube.com/@Shortcat321)._
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## **Tips** for building agents ...
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    1. **Learn your inference provider's API** (not just your library/framework of choice.)
       * This project is using OpenAI's Chat Completions API, [not Resopnses](https://platform.openai.com/docs/guides/migrate-to-responses).
       * There are many options for running models locally. **I prefer [LM Studio](https://lmstudio.ai/)**.
    2. **Know your "roles"**, how messages work together to create context.
       * https://model-spec.openai.com/2025-09-12.html#definitions
    3. **Write a script**, each role having its lines
       * You may find that writing out full scenarios before code has ... benefits.

    Implementation? Your constraints and preferences will guide you. **I kinda like [Pydantic AI](https://ai.pydantic.dev/)**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## **Real quick**: How to Play Go Fish
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The player's goal is to collect books of four cards of the same rank. (Example: four Kings is a book.)

    1. On `YourTurn`, look at your cards and say `GiveMeYour` {rank} cards for any rank you currently hold.
    2. Your opponent receives `GiveMeYour` {rank} cards and responds `HereAreMy` {rank} {cards} if they can.
    3. If your opponent doesn't have any {rank} cards they will say `GoFish`, and you will receive a card from the pond.

    The game ends when there are no more fish in the pond (no cards remaining).

    In the end, **the player with the most "books" of cards (4 cards of the same rank) wins!**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## **We need**: Cards

    A **Card is a Rank + Suit string**, such as "Q♥".

    Let's combine `Rank` and `Suit` Enums into `Card`s.
    """)
    return


@app.cell
def _():
    class Rank(str, Enum):
        ACE = "A"
        TWO = "2"
        THREE = "3"
        FOUR = "4"
        FIVE = "5"
        SIX = "6"
        SEVEN = "7"
        EIGHT = "8"
        NINE = "9"
        TEN = "10"
        JACK = "J"
        QUEEN = "Q"
        KING = "K"

    class Suit(str, Enum):
        HEARTS = "♥"
        DIAMONDS = "♦"
        CLUBS = "♣"
        SPADES = "♠"

    class CardStr(str):
        @property
        def rank(self) -> Rank:
            return Rank(self[:-1])

    # Card, with instance method `rank()`
    Card = Enum(
        'Card',
        {f"{rank.name}_{suit.name}": f"{rank.value}{suit.value}" for suit in Suit for rank in Rank},
        type=CardStr,
    )
    return Card, Rank


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## **We need**: Models!
    """)
    return


@app.cell
def _():
    SETTINGS = ModelSettings(temperature=0)

    @dataclass
    class Models:
        # small = OpenAIChatModel("llama-3.2-3b-instruct", settings=SETTINGS)
        small = OpenAIChatModel("mistralai/magistral-small-2509", settings=SETTINGS)
        medium = OpenAIChatModel("openai/gpt-oss-20b", settings=SETTINGS)
    return (Models,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Player State & Actions

    Remember that `state` is for Graphs; Agents are stateless and have `deps`.

    1. A Graph's `state` may contain all or part of its Agent's `deps`
    2. A Graph's `deps` are for objects or data which is important _not_ to serialize in `state` persistence (None in this project)
    3. A Graph's `state` is directly mutable ... take care when `ctx.state.field = new_value`

    A couple of thoughts on mutating state in Graphs:

    1. Consider a pattern of separate Nodes in your graph for _using_ state (and creating new values) vs _mutating_ state (applying changes and new values to `ctx.state`)
    2. If that's too heavy, ensure that within a Node, ALL state mutations happen _immediately_ before returning the next Node (not sprinkled through the Node's `run` procedure.)
    """)
    return


@app.cell
def _(Card, Final, Rank):
    # PLAYER STATE
    #
    # A `Turn` is Player-specific, representing one Player's full turn at a time.

    @dataclass
    class Turn:
        """A Player's Turn."""
        player: Final[Player]
        action: YourTurn | GiveMeYour | HereAreMy | GoFish | Act = field(default_factory=lambda: YourTurn())
        acting_after: None | YourTurn | GiveMeYour = None

    @dataclass
    class Player:
        """A Player's cards in hand, and collected books by Rank."""
        _cards: List[Card] = field(default_factory=list)
        _books: List[Rank] = field(default_factory=list)
        messages: List[ModelMessage] = field(default_factory=list)
        plan: str = field(default="")

        @property
        def cards(self) -> List[Card]: return self._cards

        @property
        def books(self) -> List[Rank]: return self._books

        def receive(self, card: Card):
            self._cards.append(card)
            ranks = Counter(card.rank for card in self._cards)

            self._books.extend([rank for rank, count in ranks.items() if count == 4])
            self._cards = sorted([card for card in self._cards if card.rank not in self._books])

        def give(self, card: Card):
            self._cards.remove(card)

    # DECISION ACTIONS
    #
    # Each action conveys its own `user_prompt` to the Agent, based on the `Turn` state.

    class YourTurn(BaseModel):

        def user_prompt(self):
            return dedent(f"""\
                Your goal is to collect all four cards of each Rank.

                Think about which [rank] you already have that you want more of and respond with: 
                  Give me your [rank]'s

                The [rank] you ask for MUST already in your hand.
            """).strip()

    class GiveMeYour(BaseModel):
        """Give Me Your cards of the requested Rank."""
        rank: Rank = Field(description=f"One of: {', '.join(rank.value for rank in Rank)}")

        def user_prompt(self):
            return dedent(f"""\
                A player has asked for your cards of rank: {self.rank.value}.

                Your MUST respond with a list of ALL the rank {self.rank.value} [cards] in your hand:
                  Here are my {self.rank.value}'s: [cards]

                Or, ONLY if you do not have ANY cards of rank {self.rank.value}, respond with the phrase:
                  Go Fish!
            """).strip()

    class PlanYourNextTurn(BaseModel):
        """Plan your next turn based on the outcome of your previous turn."""
        action: GiveMeYour
        outcome: HereAreMy | GoFish

        def user_prompt(self):
            rank_str = self.action.rank.value

            if isinstance(self.outcome, HereAreMy):
                outcome_str = f"Here are all my {rank_str}'s: {', '.join(card.value for card in self.outcome.cards)}"
            else:
                outcome_str = f"I don't have any {rank_str}'s. Go Fish!"

            return dedent(f"""\
                On your turn, you said to your opponent:
                  Give me your {self.action.rank.value}'s

                Your opponent responded with:
                  {outcome_str}

                Based on your request and your opponent's response, 
                reply with your two sentence plan for which rank to request on your next turn.
            """.strip())

    # MOVE CARDS ACTIONS

    class HereAreMy(BaseModel):
        """Here Are My cards from my hand of the requested Rank"""
        cards: List[Card] = Field(
            description="List of requested Cards.",
        )
        def __init__(self, *args, **kwargs):
            # print("HereAreMy", repr(args), repr(kwargs))
            return super().__init__(*args, **kwargs)

    class GoFish(BaseModel):
        """Say Go Fish!"""
        pass

    class Act(BaseModel):
        intent: str

        def user_prompt(self):
            return dedent(f"""\
                Call the appropriate tool to act based on your decision:
                > {self.intent}
            """).strip()
    return (
        Act,
        GiveMeYour,
        GoFish,
        HereAreMy,
        PlanYourNextTurn,
        Player,
        Turn,
        YourTurn,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## **Player** Agents & Graph

    The Player's Graph coordinates "Thinking", "Acting", and "Reflecting" Agents.
    """)
    return


@app.cell
def _(
    Act,
    GiveMeYour,
    GoFish,
    HereAreMy,
    Models,
    PlanYourNextTurn,
    Rank,
    Turn,
    YourTurn,
):
    # AGENTS

    def player_agent_instructions(ctx: RunContext[Turn]):
        action = ctx.deps.action
        player = ctx.deps.player

        return dedent(f"""
            You are playing the card game Go Fish!

            Cards in your hand: {', '.join(card.value for card in player.cards)}
            Ranks in your hand: {', '.join(card.rank.value for card in player.cards)}

            {"Your plan:" + player.plan if player.plan else ""}

            Make decisions quickly!
        """).strip()

    # THINKING AGENT

    player_thinking_agent = Agent(
        Models.small,
        deps_type=Turn,
        instructions=player_agent_instructions,
    )

    async def player_acting_agent_prepare_output_tools(ctx: RunContext[Turn], tools: List[ToolDefinition]) -> List[ToolDefinition]:
        if isinstance(ctx.deps.acting_after, YourTurn):
            return [tool for tool in tools if tool.name.endswith("GiveMeYour")]
        return [tool for tool in tools if not tool.name.endswith("GiveMeYour")]

    # ACTING AGENT

    player_acting_agent = Agent(
        Models.medium,
        deps_type=Turn,
        output_type=[GiveMeYour, HereAreMy, GoFish],
        output_retries=3,
        prepare_output_tools=player_acting_agent_prepare_output_tools,
        instructions=player_agent_instructions,
    )

    # REFLECTING AGENT

    player_reflecting_agent = Agent(
        Models.medium,
        deps_type=Turn,
        instructions=player_agent_instructions,
    )

    @player_acting_agent.output_validator
    def player_acting_agent_output_validator(ctx: RunContext[Turn], output: GiveMeYour | HereAreMy | GoFish):
        print(f"ON_ACTION: {repr(ctx.deps.acting_after)} THOUGHT: {repr(ctx.deps.action)} NEXT_ACTION: {repr(output)}")

        try:
            if isinstance(output, GiveMeYour):
                if not output.rank in Rank:
                    raise ModelRetry(f"Rank {output.rank.value} is not valid.")
                if not output.rank in [card.rank for card in ctx.deps.player.cards]:
                    raise ModelRetry(f"Rank must already be in your hand: {' '.join(card.rank.value for card in ctx.deps.player.cards)}")
                return output

            if isinstance(output, HereAreMy):
                if not output.cards:
                    raise ModelRetry(f"Provide cards from your hand {' '.join(card.value for card in ctx.deps.player.cards)} OR say Go Fish!")
                if not set(output.cards).issubset(ctx.deps.player.cards):
                    raise ModelRetry(f"Cards may ONLY be from your hand: {' '.join(card.value for card in ctx.deps.player.cards)}.")
                return output

            if isinstance(output, GoFish):
                if ctx.deps.acting_after.rank in [card.rank for card in ctx.deps.player.cards]:
                    raise ModelRetry(f"You have rank {ctx.deps.acting_after.rank.value} in your hand, say Here Are My.")
                return output
        except Exception as e:
            print(f"INVALID: {repr(e)}")
            raise

        raise ModelRetry(f"Output {output} is not allowed.")

    # PLAYER GRAPH

    @dataclass
    class Thinking(BaseNode):

        async def run(self, ctx: GraphRunContext[Turn]) -> Acting | Reflecting:
            state = ctx.state
            action = state.action
            player = state.player

            thinking = await player_thinking_agent.run(
                user_prompt=state.action.user_prompt(),
                deps=state,
            )
            thought = thinking.output

            player.messages = thinking.all_messages()
            state.acting_after = action

            if isinstance(action, PlanYourNextTurn):
                return Reflecting(thought=thought)

            state.action = Act(intent=thought)
            return Acting()

    @dataclass
    class Acting(BaseNode):

        async def run(self, ctx: GraphRunContext[Turn]) -> End[GiveMeYour | HereAreMy | GoFish]:
            state = ctx.state
            player = state.player
            action = state.action

            # with capture_run_messages() as messages:  # Some models struggle with tool calling
            acting = await player_acting_agent.run(
                user_prompt=action.user_prompt(),
                deps=state,
                message_history=state.player.messages,
            )

            player.messages.extend(acting.new_messages(output_tool_return_content=acting.output))
            return End(acting.output)

    @dataclass
    class Reflecting(BaseNode):
        thought: str

        async def run(self, ctx: GraphRunContext[Turn]) -> End[str]:
            state = ctx.state
            player = state.player

            user_prompt = dedent(f"""\
                This turn is now finished.

                {"Your current strategy: " + player.plan if player.plan else ""}

                Your new observation: {self.thought}

                Reply with an updated two sentence strategy.
            """).strip()

            reflecting = await player_reflecting_agent.run(
                user_prompt=user_prompt,
                deps=state,
                # message_history=state.player.messages,
            )
            reflection = reflecting.output

            player.plan = reflection
            return End(reflection)


    player_graph = Graph(nodes=[Thinking, Acting, Reflecting], )
    return Thinking, player_graph, player_thinking_agent


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Player Agent Evals

    Hey, these aren't [evals](https://www.lennysnewsletter.com/p/why-ai-evals-are-the-hottest-new-skill)!
    """)
    return


@app.cell
async def _(Card, Player, Turn, player_thinking_agent):
    _turn = Turn(
        player=Player(_cards=(Card.THREE_HEARTS, Card.FIVE_SPADES, Card.QUEEN_DIAMONDS, Card.QUEEN_SPADES)),
    )

    _ = await player_thinking_agent.run(
        user_prompt=_turn.action.user_prompt(),
        deps=_turn,
    )
    print(_.output)  # Give me your Q's
    return


@app.cell
async def _(Card, GiveMeYour, Player, Rank, Turn, player_thinking_agent):
    _turn = Turn(
        action=GiveMeYour(rank=Rank.QUEEN), 
        player=Player(_cards=(Card.TWO_HEARTS, Card.QUEEN_SPADES, Card.KING_DIAMONDS, Card.QUEEN_DIAMONDS)),
    )

    _ = await player_thinking_agent.run(
        user_prompt=_turn.action.user_prompt(),
        deps=_turn,
    )

    print(_.output)  # "Here are my Q's: Q♠, Q♦"
    return


@app.cell
async def _(Card, GiveMeYour, Player, Rank, Turn, player_thinking_agent):
    _turn = Turn(
        action=GiveMeYour(rank=Rank.KING), 
        player=Player(_cards=(Card.TWO_HEARTS, Card.QUEEN_SPADES, Card.KING_DIAMONDS, Card.QUEEN_DIAMONDS)),
    )

    _ = await player_thinking_agent.run(
        user_prompt=_turn.action.user_prompt(),
        deps=_turn,
    )

    print(_.output)  # "Here are my K's: K♦"
    return


@app.cell
async def _(Card, GiveMeYour, Player, Rank, Turn, player_thinking_agent):
    _turn = Turn(
        action=GiveMeYour(rank=Rank.THREE), 
        player=Player(_cards=(Card.ACE_HEARTS, Card.QUEEN_SPADES, Card.KING_DIAMONDS, Card.TWO_CLUBS)),
    )

    _ = await player_thinking_agent.run(
        user_prompt=_turn.action.user_prompt(),
        deps=_turn,
    )

    print(_.output)  # "Go Fish!"
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Player Graph Evals
    """)
    return


@app.cell
async def _(Card, Player, Thinking, Turn, player_graph):
    _ = await player_graph.run(
        Thinking(),
        state=Turn(
            player=Player(_cards=(Card.THREE_HEARTS, Card.FIVE_SPADES, Card.KING_DIAMONDS, Card.FIVE_CLUBS)),
        ))

    print(_.output)  # GiveMeYour(rank=<Rank.FIVE: '5'>)
    return


@app.cell
async def _(Card, GiveMeYour, Player, Rank, Thinking, Turn, player_graph):
    _ = await player_graph.run(
        Thinking(),
        state=Turn(
            action=GiveMeYour(rank=Rank.FIVE),
            player=Player(_cards=(Card.TWO_HEARTS, Card.FIVE_DIAMONDS, Card.QUEEN_DIAMONDS, Card.FIVE_HEARTS)),
        ))

    print(_.output)  # HereAreMy(cards=[<Card.FIVE_HEARTS: '5♥'>, <Card.FIVE_DIAMONDS: '5♦'>])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Game Graph
    """)
    return


@app.cell
def _(
    Card,
    GoFish,
    HereAreMy,
    PlanYourNextTurn,
    Player,
    Thinking,
    Turn,
    YourTurn,
    player_graph,
):
    @dataclass
    class GameState:
        players: List[Player] = field(default_factory=list)
        cards_remaining: List[Card] = field(default_factory=list)

    @dataclass
    class NewGame(BaseNode):
        """Set up a new two-player game."""

        async def run(self, ctx: GraphRunContext[GameState]) -> Dealing:
            deck = list(Card)
            shuffle(deck)

            ctx.state.cards_remaining = deck
            ctx.state.players = [Player(), Player()]

            assert len(ctx.state.cards_remaining) == 52
            assert len(ctx.state.players) == 2
            return Dealing()

    @dataclass
    class Dealing(BaseNode):
        """Deal seven cards to each Player."""

        async def run(self, ctx: GraphRunContext[GameState]) -> Playing:
            players = ctx.state.players
            deck = ctx.state.cards_remaining

            for i in range(7):  # TODO: CHANGE TO 7
                for player in players:
                    card, *deck = deck
                    player.receive(card)

            ctx.state.cards_remaining = deck
            return Playing(0)

    @dataclass
    class Playing(BaseNode):
        player_idx: int

        async def run(self, ctx: GraphRunContext[GameState]) -> Receiving:
            state = ctx.state
            player = state.players[self.player_idx] 
            opponent_idx = (self.player_idx+1) % 2
            opponent = state.players[opponent_idx]
            print("-----")
            print(f"POND: {len(state.cards_remaining)} remaining")
            print(f"PLAYER: {', '.join(card.value for card in sorted(player.cards))}, {player.books}")
            print(f"PLAYER's PLAN: {player.plan}")
            print(f"OPPONENT: {', '.join(card.value for card in sorted(opponent.cards))}, {opponent.books}")
            print("-----")

            with logfire.span("Turn: Player {idx}", idx=self.player_idx):
                with logfire.span("Player: {idx}", idx=self.player_idx):
                    # Player must say `GiveMeYour` {Rank} cards
                    gmy = await player_graph.run(
                        Thinking(),
                        state=Turn(player=player, action=YourTurn()),
                    )

                with logfire.span("Opponent: {idx}", idx=opponent_idx):
                    # Opponent must say `HereAreMy` {Cards of Rank} OR `GoFish`!
                    ham = await player_graph.run(
                        Thinking(),
                        state=Turn(player=opponent, action=gmy.output),  # GiveMeYour
                    )

                with logfire.span("Player: {idx}", idx=self.player_idx):
                    # Player must reflect on their Turn and plan the next Turn
                    pln = await player_graph.run(
                        Thinking(),
                        state=Turn(player=player, action=PlanYourNextTurn(
                            action=gmy.output,
                            outcome=ham.output,
                        )),
                    )

            # Clear player messages at the end of the round
            for player in state.players:
                player.messages = []
            return Receiving(self.player_idx, ham.output)

    @dataclass
    class Receiving(BaseNode):
        player_idx: int
        action: HereAreMy | GoFish

        async def run(self, ctx: GraphRunContext[GameState]) -> Playing | End:
            state = ctx.state
            player = state.players[self.player_idx] 

            opponent_idx = (self.player_idx+1) % 2
            opponent = state.players[opponent_idx]

            if isinstance(self.action, HereAreMy):
                for card in self.action.cards:
                    opponent.give(card)
                    player.receive(card)

            if isinstance(self.action, GoFish):
                if not state.cards_remaining:
                    return End(state.players)

                card = choice(state.cards_remaining)
                state.cards_remaining.remove(card)
                player.receive(card)

            return Playing(opponent_idx)


    game_graph = Graph(nodes=[NewGame, Dealing, Playing, Receiving])
    return GameState, NewGame, game_graph


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # **Play** a full Game!
    """)
    return


@app.cell
async def _(GameState, NewGame, game_graph):
    from datetime import datetime

    with logfire.span("NewGame {ts}", ts=datetime.now().isoformat()):
        run = await game_graph.run(NewGame(), state=GameState())
        pass
    print(run)
    return


if __name__ == "__main__":
    app.run()
