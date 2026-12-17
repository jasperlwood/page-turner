# Page Turner: free, open tools for string players

I'm Jasper Wood, a Canadian violinist. I've taught at the University of British Columbia for 23 years and I'm a full professor there: Professor of Violin and Chamber Music; Associate Director, Undergraduate; and Chair, Strings Division.
- UBC profile: https://music.ubc.ca/profile/jasper-wood/
- UBC strings (Chair): https://music.ubc.ca/research/areas-of-study/performance-strings/
- My playing: https://www.youtube.com/user/jasperwoodviolinist

**Why I'm building this.** Every string player knows the problem of the awkward page turn: a break in the middle of a phrase, or no rest at all. Most page-turn tools aren't made with musicians' needs in mind. After two decades of teaching, I know how much small, practical tools matter, and I know there is a community of players and teachers who would happily share them, suggest improvements and help each other.

**Why now.** I'm on sabbatical until June 30, 2027, so I have about six months of dedicated time to build these tools, open them up and get a community going.

**What's working: Page Turner.** Page Turner re-paginates clean printed string parts for the iPad so page turns fall at barlines after rests. It keeps the original engraving: it cuts and rearranges the printed music and never re-engraves it. Every line carries its bar numbers, and a bar-count check confirms that no bar is lost or duplicated. It runs as a locally installed web app, so the music stays on the player's own device. The logic is plain, rule-based code, not AI, so it behaves the same way every time. It grades each turn by the length of the rest before it, from excellent down to poor. And the musician always has the final say: you can place or remove any turn, and the app will explain why a spot may not be ideal but will never block your choice.

I built it with AI coding tools working in turns: Gemini does the first build, Claude reviews, and Grok Build finishes and maintains the code. Grok Build took Page Turner to its public release. It added the open-source licence and this README, and checked the whole code history to make sure no copyrighted music or private files were included. When I tested it with my own Brahms part, Grok Build fixed the bugs I found: a failed download, a PDF that Acrobat and the iPad couldn't open cleanly, and overlapping lines hiding ink. Each fix came with an automated test. It also made custom page turns work the way a musician thinks, by naming the bar that starts the new page.

- Code: [REPO LINK] (code only; no copyrighted music is included)
- Demo on a public-domain part: [DEMO LINK]

**Next: Sheet Music Scanner.** A free, rule-based scanner made for sheet music. It turns phone photos into clean pages in a single PDF: it flattens each page using the staff lines, splits two-page spreads, works out which way is up, and crops to the music, cleaning up only by brightness and contrast so no marking is ever lost. It is in active development.

**An open community.** The code will be public on GitHub. Musicians can suggest tweaks, report problems and share ideas, and teachers can pass the tools on to their students. I'd like this to be something players build together, not just one professor's project.

**Teaching other musicians.** I'm planning a separate YouTube channel and written guides that show musicians how AI can take care of the busy work around a music career, using Grok Bot: calendar, email, bookings, studio management, travel weather while driving, and flight status. The plan has four stages:
1. Install Linux on an old mini PC (written for people coming from Windows)
2. Install Grok Build
3. Set up Grok Bot and connect it to Gmail, Calendar and Drive
4. Build a website

Grok is also helping me rebuild my professional website, launching in January, which will include a section for these tools and guides.

**Built to last.** With open code, suggestions from the community, and Grok Build handling ongoing maintenance, I believe this can become a self-sustaining project that keeps serving musicians well beyond my sabbatical.

## Install

Page Turner needs Python 3.11 or newer. These commands create a virtual environment in `.venv` and install the app and the test runner.

On Debian or Ubuntu, install the venv package first if `python3 -m venv` says that ensurepip is not available:

```bash
sudo apt install python3-venv
```

### Linux and macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### Windows (PowerShell)

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If `py` is not available, use `python` instead of `py -3`. That `python` must be 3.11 or newer.

## Use

From the repository root, with the virtual environment activated, start the local web app:

```bash
python -m pageturner.web
```

Open http://127.0.0.1:8000 . The process listens on port 8000 and prints a Wi-Fi address for an iPad on the same network. Uploaded PDFs and generated pages are written under `out/web_sessions`. Stop the server with Ctrl-C.

To listen only on this computer, or to choose another port:

```bash
python -m pageturner.web --host 127.0.0.1 --port 8000 --work-dir out/web_sessions
```

The same install also provides a command-line tool. It writes an iPad PDF, a report, and a cache into the output folder:

```bash
pageturner "/path/to/part.pdf" --out-dir out/my_part
```

In the web app, the bar you type is the first bar of the new page: `I:127` puts bar 127 at the top. A fixes file uses the same words, `page starts at I:127` and `no page starts at I:127`. An older file that says `turn after I:126` still makes that same turn. A pickup before bar 1 is not a numbered bar.

Run the tests from the repository root:

```bash
python -m pytest
```

A test that needs a private part looks in `PAGE_TURNER_PRIVATE_DIR` and skips that part when the file is not there.

Music files stay on your own computer and must never be committed.
