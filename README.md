# Cram Clash

A quiz game that turns your own lecture notes into game-show boards, remembers the answers you
miss, and builds a "Seasonal Quiz" from your weakest topics.

## Problem Statement

When students revise, they often just reread their slides, which feels productive but does not
show them what they have actually forgotten. General quiz apps do not know what is in their own
lecture, and they do not remember which topics the student keeps getting wrong. Cram Clash uses AI
to read the student's lecture and turn each topic into a game board, and then it keeps track of
their weak topics so the next quiz focuses on them.

## Tech Stack

- **Language:** Python 3.10 or later (tested on Python 3.11)
- **Web interface:** Gradio with custom CSS for the game-show look
- **AI:** Groq (model `qwen/qwen3.8-27b`, free tier)
- **Other libraries:** pypdf (reading lecture PDFs), SQLite (saving results), python-dotenv (settings), pytest (tests)

## How It Works

The AI only suggests things. Plain Python code checks everything the AI sends back before the game
uses it, and all the scoring and progress tracking is done in code.

```mermaid
flowchart LR
    A[Lecture PDF] --> B[Topic checklist<br/>AI, checked by code,<br/>saved once]
    B --> C[Board for one topic<br/>AI, checked by code]
    C --> D[Player guesses]
    D --> E[Matcher<br/>exact, alias, typo,<br/>then AI judge]
    E --> F[Game rules<br/>code only]
    F --> G[(SQLite<br/>results per topic)]
    G --> H[Seasonal Quiz<br/>weakest topics]
    H --> C
```

1. **Topic checklist:** the AI lists the main topics in the lecture with their page ranges. The code
   checks it (4 to 12 topics, real page numbers, no duplicates) and saves it, so each lecture only
   needs this step once.
2. **Board:** for one topic, the AI writes a question with 4 to 6 hidden answers, points that add up
   to 100, a clue for each answer and some wrong options for multiple-choice mode. Only that topic's
   pages are sent, which keeps each request small. If the board breaks a rule, the code tells the AI
   what was wrong and asks once more.
3. **Matching a guess:** the code first tries an exact match, then the answer's other names, then a
   small spelling mistake. The AI judge is only asked when none of these work, and the code still
   checks its reply. If the AI fails, the player does not get a strike for it.
4. **Weak topics:** after every round, each answer is saved as found, found with a clue, or missed.
   A topic's mastery is the average of its last 10 results. The Seasonal Quiz picks the weakest
   topics and tells the AI which answers the player missed last time.

## Setup Instructions

1. Clone the repository and go into the folder:
   ```bash
   git clone https://github.com/behsty/cram-clash.git
   cd cram-clash
   ```
2. Create a virtual environment with Python 3.10 or later (3.11 recommended) and install the libraries:
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Copy the settings file and add your own API key:
   ```bash
   cp .env.example .env
   ```
   Open `.env` and paste your free key from https://console.groq.com into `GROQ_API_KEY`.
4. Run the tests (optional, no API key needed because they use a fake AI):
   ```bash
   python -m pytest
   ```
5. Start the app and open http://127.0.0.1:60004 in your browser:
   ```bash
   python app.py
   ```

There is also a terminal version for quick testing: `python -m src.game path/to/lecture.pdf`

## Usage Examples

**1. Upload a lecture and see its topics**

Input: upload `Week2_Probablity.pdf` (52 pages).
Output: a checklist of the lecture's topics with page ranges, and a status for each one.

![Topic checklist](docs/screenshots/checklist.png)

**2. Play a round in open-ended mode**

Input and output, typed one at a time on the "Bayes' Rule" board:

| You type | The game says |
|---|---|
| `posterior` | Posterior: +25 points! |
| `likelyhood` | Likelihood: +30 points! (matched by typo) |
| `variance` | Not on the board. Strike 1 of 3. |
| `variance` again | You already tried 'variance'. No strike this time. |

![Open-ended round](docs/screenshots/open-round.png)

**3. Use a clue or switch to multiple choice**

Input: ask for the clue on tile 4.
Output: "Clue for tile 4: The overall chance of seeing the evidence at all. (now worth 7 points)"

In multiple-choice mode you pick from the real answers mixed with wrong options from the same
lecture, so it is easier and does not use the AI at all after the board is made.

![Multiple-choice round](docs/screenshots/mcq-round.png)

**4. End of a round and your progress**

When the round ends, the answers you missed are shown with their page number and a short
explanation, and your progress is saved.

![End of round](docs/screenshots/round-end.png)
![Progress after a few rounds](docs/screenshots/progress.png)

## Known Limitations

- **Groq's free tier is small.** Each request can only be about 7,000 tokens, so the first step
  (making the checklist) only works for lectures up to roughly 25 to 30 pages of dense text. Groq
  also allows about 100 requests a day. Longer lectures need the Claude option.
- **The AI can still make odd boards.** The code checks the format, the points and the page
  numbers, but it cannot fully check whether an answer is the best wording or whether the points
  match how important each answer really is.
- **One player only.** There are no accounts, so everyone using the same computer shares one set of
  progress. A round that is not finished is lost if the app is restarted.
- **Scanned PDFs do not work.** The lecture needs selectable text, because there is no OCR.
- **Time Constrain** did not allow for more features to be implemented. (Account login over local cache, versatile quiz types, process kill/timeout)

## Future Improvements

- Add a "steal" round with a computer opponent and a timer, to make it feel more like a real game show.
- Let students edit the topic checklist, and add user accounts so classmates can each track their own progress.
- Add a local harnessed AI bot that further elaborates using both local and web hybrid answers.

## AI Use

The code was written with help from Claude. I came up with the idea and tested, debugged and vetted through the codes to ensure concepts from lessons are applied properly.
