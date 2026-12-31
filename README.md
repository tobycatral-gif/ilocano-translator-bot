# Live transcriber and English translator for Discord (Ilocano, Tagalog, English)

A Discord bot that sits in your voice channel, listens to everyone speaking, and posts a transcript of what was said plus the English translation in a text channel a few seconds later. It auto-detects Ilocano, Tagalog or English; English speech is simply transcribed. It can also translate typed messages in any language.

You use it from the normal Discord app, on phone or computer. The bot itself runs on a server.

**Status:** the code installs and the audio pipeline passes its tests, but it has not yet been run against a live Discord server. Expect to send one or two error messages back for fixing on the first run.

## What you need

| Thing | Why | Cost |
|---|---|---|
| Discord bot account | The bot's identity in your server | Free |
| Claude API key | Does the translation | Pay per use (small for this) |
| A server with 8 GB RAM | Runs the bot and the Ilocano speech model | Paid monthly; check the host's current pricing |
| GitHub account | How the host receives the code | Free |

No terminal is needed for any step. A computer is much easier than a phone for steps 3 and 4.

## Step 1: Create the bot in Discord

1. Go to https://discord.com/developers/applications and sign in.
2. **New Application**, name it (for example "Translator"), create.
3. Open the **Bot** page in the left menu.
4. Under **Privileged Gateway Intents**, switch on **Message Content Intent**. Save.
5. Press **Reset Token**, then **Copy**. Keep this token private; you paste it into the host in step 4. Anyone with it controls the bot.

## Step 2: Invite the bot to your server

1. In the same application, open **OAuth2**, then the URL generator.
2. Under scopes tick **bot** and **applications.commands**.
3. Under bot permissions tick **View Channels**, **Send Messages**, **Read Message History**, and **Connect**.
4. Copy the generated URL, open it, pick your server, authorize.

You need "Manage Server" permission on that Discord server to add a bot.

## Step 3: Get a Claude API key

1. Sign in to the Claude Console (the developer site for the Claude API).
2. Add a payment method or credit.
3. Create an API key and copy it. Keep it private too.

## Step 4: Put the code on a host

Any host that runs a Dockerfile and offers 8 GB of RAM works. The steps below describe Railway; button names can differ slightly.

1. On GitHub, create a new **private** repository.
2. Unzip this project. In the repository choose **Add file → Upload files** and drag in everything from the unzipped folder (the `bot` and `stt` folders, `Dockerfile`, `start.sh`, and the rest). Commit.
3. On the host, create a new project and choose **Deploy from GitHub repo**, then pick that repository. It detects the Dockerfile on its own.
4. Open the service's **Variables** page and add:
   - `DISCORD_TOKEN` = the token from step 1
   - `ANTHROPIC_API_KEY` = the key from step 3
5. Add a **Volume** mounted at `/data`. This stores the speech model so it is not downloaded again on every restart.
6. Check the service is allowed at least **8 GB of memory**.
7. Deploy. The first start takes several minutes because it downloads the speech model (about 4 GB). The log shows "Speech model ready." and then "Logged in as …" when it is online.

Do not paste the token or API key into Discord, GitHub, or a chat. They go only in the host's Variables page.

## Step 5: Use it

In any text channel of your server:

| Command | What it does |
|---|---|
| `/translate join` | Bot joins the voice channel you are in and posts translations in the channel where you ran the command |
| `/translate leave` | Bot leaves |
| `/translate language` | Choose Auto-detect, Ilocano, Tagalog, or English |
| `/translate text on:True` | Also translate typed messages in this channel |

Tell people in the call that the bot is transcribing them.

## What to expect

- **Delay:** a translation appears after the speaker pauses, usually several seconds later. Auto-detect transcribes each phrase three times (Ilocano, Tagalog, English), so picking a fixed language with `/translate language` is about three times as fast.
- **Accuracy:** the speech model (Meta MMS) supports Ilocano, but it was trained mostly on people reading text aloud. Clear, steady speech works best; fast casual talk, overlapping voices and background noise will produce errors. Claude repairs what it can before translating.
- **Quiet or muffled voices:** the bot filters rumble, lifts the treble and raises the level before transcribing, and Claude reconstructs garbled phrases. Low-confidence results are posted marked "unclear audio, best guess". It cannot recover speech the microphone never picked up.
- **Other spoken languages:** speech in a language that is not in `STT_LANGS` comes out garbled and is posted as a low-confidence guess or skipped. Typed messages are translated from any language.
- **Settings reset** if the bot restarts: run `/translate join` again.
- **Stage channels** are not supported; use a normal voice channel.

## Optional settings (host Variables page)

| Variable | Default | Meaning |
|---|---|---|
| `CLAUDE_MODEL` | `claude-haiku-5-5` | Claude model used for translation. A larger model is more accurate and slower. |
| `SILENCE_MS` | `800` | How long a pause ends a phrase |
| `ENHANCE` | on | Cleans up quiet or muffled speech before transcribing. Set to `0` to turn off. |
| `MIN_LEVEL` | `0.003` | Loudness below which audio is treated as silence. Lower it to catch very quiet voices; raise it if background noise triggers translations. |
| `MAX_PHRASE_MS` | `20000` | Longest single phrase before it is cut and translated |
| `STT_LANGS` | `ilo,tgl,eng` | Spoken languages auto-detect tries, as MMS language codes. Add another code (for example `ceb` for Cebuano) to cover it; each one makes auto-detect slower. |
| `STT_THREADS` | all CPU cores | CPU threads for speech recognition |

## If something goes wrong

Open the host's **Logs** page and copy the last 20 lines.

| Log says | Meaning |
|---|---|
| `Missing DISCORD_TOKEN or ANTHROPIC_API_KEY` | A variable in step 4 is missing or misnamed |
| `Used disallowed intents` | Message Content Intent is not switched on (step 1.4) |
| `Waiting for the speech model to load…` for more than 15 minutes | Not enough memory, or the download is failing |
| Container restarts repeatedly | Usually out of memory: raise the limit to 8 GB |
| Bot joins but posts nothing | Check it has Send Messages permission in that text channel |

## Files

- `bot/index.js` – Discord bot: voice capture, commands, translation
- `bot/audio.js` – converts Discord audio to what the speech model expects
- `stt/server.py` – speech-to-text service (Meta MMS, Ilocano + Tagalog)
- `Dockerfile`, `start.sh` – run both together in one container
