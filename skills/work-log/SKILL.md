---
name: work-log
description: Write a standup or weekly update from the user's OpenCode sessions — what they worked on, grouped by project, with the PRs they opened — show it in chat, and send it to Slack only when the user asks. Use when asked for a standup, a work log, a weekly update, "what did I do yesterday/this week", or a summary of recent work for a status update.
---

# Work log

Builds the update from `op2 sessions log`, which reports each session active in
a window with the days it was used, the tickets it mentioned, and the pull
requests it created. Read-only everywhere: the update goes to chat, and to
Slack only when the user asks for it there.

## 0. Load the settings

Read `${XDG_CONFIG_HOME:-$HOME/.config}/opencode-power-pack/config.json` if it
exists. Every field is optional:

```json
{
  "time_zone": "America/Toronto",
  "slack_user_id": "U0123456789",
  "exclude_repos": ["scratch"]
}
```

- `time_zone`: IANA zone for days and the window. Defaults to the system
  zone, which on a remote machine is often UTC rather than the user's.
- `slack_user_id`: the user's own Slack ID, used as the destination when they
  ask for the update on Slack without naming a channel or person.
- `exclude_repos`: repositories whose sessions are not work to report, such as
  automated jobs.

Below, `$ZONE` is `time_zone`. When it is not set, drop `TZ=$ZONE` and
`--tz "$ZONE"` from the commands so they use the system zone.

## 1. Pick the window

Use what the user asks for; otherwise:

- **Standup** (the default): the previous workday, from 00:00 until now.
  Monday looks back to Friday.
- **Weekly update**: Monday 00:00 of the current week until now, or the
  previous week when asked on a Monday.

`--since` and `--until` need ISO 8601 with an offset:

```sh
n=$(case $(TZ=$ZONE date +%u) in 1) echo 3;; 7) echo 2;; *) echo 1;; esac)
TZ=$ZONE date -d "today 00:00 $n days ago" -Iseconds
```

## 2. Gather

```sh
op2 sessions log --since <start> --tz "$ZONE" --format json
```

Add `--exclude-repo <name>` for each entry in `exclude_repos`.

Each record has `session` (title, repository, directory), `activeDays`,
`userMessages`, `tickets` (most mentioned first), `pullRequestsCreated`, and
`pullRequestsReferenced`. A `gh stack submit` pull request has a `number`,
`branch`, and `directory` but may have no `url`.

Then, in parallel, enrich what is there with whichever tools are available.
Skip any that are missing or fail, and note the gap in the footer:

- The main ticket of each session, from the issue tracker, for its title and
  state. With the Linear CLI: `linear issue view <ID> --json --no-comments`.
  Only tickets that are some session's first ticket; later ones are often just
  mentioned in passing.
- Each created pull request: `gh pr view <url-or-number> --json title,state,url`,
  run from its `directory` when there is no URL.
- The user's own merges in the window:
  `gh search prs --author @me --merged --merged-at ">=<start date>" --json title,url,repository --limit 30`.

## 3. Read sessions where needed

A title is usually enough. For sessions with many messages or no clear title,
read the end of the conversation to see what was concluded:

```sh
op2 sessions show <session-id>
```

Skip sessions that were only questions or explanations with nothing decided,
unless they took a large part of the window.

## 4. Write it

Write it as Markdown for chat. Convert it to Slack mrkdwn only if it is sent
to Slack.

Group by project, not by status: do not use top-level *Done* and *In
progress* sections. A project is the parent ticket or epic when there is one,
for example the parent of several sub-tickets. Otherwise it is the ticket, or
the repository for unticketed work. Name each project in plain words and add
its ticket ID. Put the projects that took the most work first. Within a
project, list what was finished first, then what is in progress with its next
step, and then any blocker or open question, labelled as such. Write outcomes,
not activity: "Added retry backoff to the uploader (PR)" rather than "Worked
on the uploader". One line per item.

Standup:

```
**Standup: <Weekday, Mon D>** (since <window start>)

**<Project name> (<PROJ-100>)**
- <outcome>. [PR #N](<url>) _(merged)_
- _In progress:_ <where it stands, what's next>
- _Blocked:_ <only if a session ended blocked or waiting on someone>

**<repo> (no ticket)**
- <outcome>

_From N sessions. <gaps, e.g. "issue tracker unavailable">_
```

A weekly update uses the same layout, titled `**Week of <Mon D>**`, and may
run longer. Never invent outcomes: if a session's
result is unclear, say what it was about rather than what it achieved. If the
user's instructions require messages written by an agent to carry an
attribution line, add it at the top.

## 5. Deliver

Show the update in chat and stop there. Do not send it anywhere on your own,
even when `slack_user_id` is set.

When the user then asks for it on Slack, convert it to mrkdwn and send it to
the channel or person they name. If they name no destination, send it to
`slack_user_id`, which delivers it as a direct message to themselves. Apply
any edits they asked for first, such as dropping sections. Confirm in one line
where it was sent. Never post to the issue tracker.
