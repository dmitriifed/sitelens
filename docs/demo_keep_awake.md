# Keeping the demo awake

The demo runs on Streamlit Community Cloud at https://sitelens.streamlit.app/.
Streamlit puts an app to sleep when it has had no traffic for 12 hours
("All apps without traffic for 12 hours go to sleep", Streamlit's
documentation, read on 27 Dec 2026). A visitor to a sleeping app sees a screen
with a button, "Yes, get this app back up!". On 20 Dec 2026 the app was back
36 seconds after that click.

## What keeps it awake

The workflow `.github/workflows/keep_awake.yml` loads the demo in a headless
browser a few times a day. If it finds the sleep screen it clicks the button
and waits for the app. If the app has not come up within five minutes, the run
fails. The script is `.github/scripts/wake_app.js`; `wake_app.test.js` tests it
against stand-in pages and never contacts the demo.

The job visits as a browser does because a plain HTTP request did not wake the
sleeping app: it was tried and timed out. Whether such a request counts as
traffic for an app that is awake was never established. An earlier version of
this note proposed a `curl` on a timer and an outside uptime monitor; neither
is relied on.

## What it cannot do

**GitHub does not run a schedule on time.** Its documentation says that
scheduled runs can be delayed when load is high and that some are dropped.
Measured on this repository, with the job asked for every 10 minutes:

| Period | Scheduled runs | Runs a day | Median gap | Longest gap |
|---|---|---|---|---|
| 1 Sep to 3 Nov 2026 | 370 | 5.8 | 4.1 h | 9.8 h |
| 20 to 27 Dec 2026 | 27 | 4.4 | 5.6 h | 9.8 h |

No gap reached 12 hours, and each of the 26 runs of the present script, from
20 to 27 Dec, found the demo awake. The margin is small. After one gap longer
than 12 hours the demo sleeps until the next run, or the next visitor, wakes
it. Since 27 Dec 2026 the workflow also asks for a run every three hours, away
from the start of the hour, and each run prints which of the two schedules
started it. Whether GitHub runs the sparse schedule more reliably is not known
yet.

**GitHub disables the schedule when the repository goes quiet.** "In a public
repository, scheduled workflows are automatically disabled when no repository
activity has occurred in 60 days" (GitHub's documentation, read on 27 Dec
2026). It happened here. The last commit before a pause was on 4 Sep 2026, the
job last ran on 3 Nov, and in December the demo was found asleep.

Nothing in this repository works around that rule. Actions exist that try to,
by committing on a timer or by re-enabling the workflow through GitHub's API.
GitHub's documentation does not say that either resets the 60 days, and the
repository of one such action, `gautamkrishnar/keepalive-workflow`, is blocked
by GitHub for a terms-of-service reason (seen on 27 Dec 2026).

So the job depends on the repository staying active. If it is left alone for
60 days:

1. The schedule stops, and the demo falls asleep 12 hours after its last
   visit.
2. Any visitor can wake it with the button. It then stays up until it has
   again had no traffic for 12 hours.
3. To restore the job: on GitHub, open Actions, choose "keep-siteLens-awake"
   and click "Enable workflow". A push to the repository within the 60 days
   prevents the disabling in the first place.

## Why the demo was not moved

A move to Hugging Face Spaces was considered in December 2026 and dropped. A
Streamlit app there has to be a Docker Space, and "Gradio and Docker Spaces
run on compute and require a paid plan to create". On the free hardware a
Space sleeps as well, when "inactive for more than a set time (currently, 48
hours)" (Hugging Face's documentation, read on 27 Dec 2026). The move would
have changed a public address, and the app would still sleep.

## Checking by hand

- Is it awake: open the demo. The landing page should appear within seconds.
- Did the job run: on GitHub, open Actions and choose "keep-siteLens-awake".
  A run's log shows what started it and the states it saw, for example
  `3.7s  awake` and `23.7s  after the hold: awake`. A run that had to wake the
  app shows `asleep` and `clicking the wake button` first.
- A failed scheduled run is reported by GitHub to the person who last changed
  the schedule in the workflow file, or who last re-enabled the workflow.
