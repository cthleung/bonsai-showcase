"""Copy the user's Chrome History files into the store once a day, and read the copies in.

Chrome keeps 90 days of history and drops the oldest day every day, so these dated copies hold
what Chrome has dropped until a loader reads them. Switch the copy job on with
BONSAI_INGEST_CHROME_HISTORY=1 and name the profile folders in accounts.json, under the account
named after this computer (its host name up to the first dot, in lower case, with every character
that isn't a letter, a digit or a hyphen written as a hyphen). The profile name is the folder's
name, such as `Default` or `Profile 1`, which `chrome://version` shows on its "Profile Path" line,
and never the name or address Chrome shows:

    {"my-pc": {"handles": {"chrome_history": ["Default", "Profile 1"]}}}

A copy goes in `snapshots/chrome_history/<account>/<profile>/<YYYY-MM-DD>.sqlite`, one a local
day for each profile, and the job deletes nothing in `snapshots/`.

Loading has a second switch, BONSAI_INGEST_CHROME_HISTORY_LOAD=1, which is off unless it says so.
With it off a pull does exactly what the copy job does and nothing else. With it on, each pull
copies first and then reads every copy that isn't in `imports` yet (ingest/sources/chrome_history/
loader.py), oldest first, as one item of kind `visit` for each `http` or `https` visit, keyed
`<account>/<profile>/<visit time>/<visit id>` with the time as Chrome writes it and the id Chrome
gives the visit in its own file. Nothing from the link or the title is in a key. The item's
`author` is the profile's folder name, its `occurred` and `day` come from this computer's clock
(`zone_from` is `pc`), its `opener` is the scrubbed link and its `title` the scrubbed title, cut
at the last space before 2,000 characters after the scrub.

The `extra` keys of a visit are stored names, so none is renamed:

    zone_from           `pc`, the shared key that says how `day` was worked out
    host                the link's host in the form a visibility rule matches on (left out when the
                        link has no plain host name)
    transition          Chrome's core type: link, typed, auto_bookmark, auto_subframe,
                        manual_subframe, generated, auto_toplevel, form_submit, reload, keyword,
                        keyword_generated, or unknown
    qualifiers          the sorted names of the qualifier bits that are set, maybe none
    synced              true when another device made the visit
    search_term         what was typed into the address bar for this results page, scrubbed, only
                        when there is one
    visit_seconds       how long the page was open, only when the file has it and it isn't zero
    foreground_seconds  how long the page was in front, with the same two conditions
"""
from __future__ import annotations

import os
import socket
import sys
import time
from datetime import datetime, timezone

from ingest.sources.chrome_history.job import Surroundings, run_pull
from ingest.sources.chrome_history.loader import LoadSurroundings, run_load
from ingest.sources.chrome_history.profiles import find_user_data_dir
from ingest.spec import PullReport, SourceContext, SourceSpec

# The second switch is read like any other, through `is_on`: BONSAI_INGEST_ plus this in capitals.
LOAD_SWITCH = "chrome_history_load"


def pull(context: SourceContext) -> PullReport:
    """Copy today's History file for each profile this computer's account names, then load.

    This is the one place that asks where Chrome's folder is, what this computer is called and
    what time it is. The load runs only when its own switch is on and the copy had the time.
    """
    surroundings = Surroundings(find_user_data_dir(os.environ, sys.platform),
                                socket.gethostname(), datetime.now().date(), time.sleep)
    report = run_pull(context, surroundings)
    if report.out_of_time or not context.settings.is_on(LOAD_SWITCH):
        return report
    return run_load(context, LoadSurroundings(None, datetime.now(timezone.utc)))


SPEC = SourceSpec(needs=(), pull=pull)
