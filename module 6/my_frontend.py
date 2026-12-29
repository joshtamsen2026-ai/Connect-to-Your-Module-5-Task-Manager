"""
Task Manager: a Streamlit frontend for the demo task API (Backend.py).

Run the two programs in two terminals:
    python Backend.py
    python my_frontend.py

ASSIGNMENT REQUIREMENTS (search this file for "REQUIREMENT")
    1. Login and logout, token in session state  -> show_login(), show_sidebar()
    2. At least two st.metric() cards            -> show_metrics()
    3. Task list with each task's status         -> show_list()
    4. Form that POSTs a new task                -> show_add_form(), deliver()
    5. Error handling: backend down, and 401     -> send_once(), show_offline(), guarded()

LOOK AND FEEL (search this file for "LOOK")
    Colours and fonts are in .streamlit/config.toml. The banner, points, levels
    and achievements are in show_banner(), get_level() and show_achievements().
    The backgrounds are in show_sky() and show_night_sky(). The animations are in
    MOTION_STYLE. They can be switched off in the sidebar.

15 EXTRA FEATURES (search this file for "FEATURE")
     1. Resilient API client: timeouts, connection reuse, safe automatic retry
     2. Parallel loading of tasks and statistics
     3. Automatic reconnect when the backend comes back
     4. Outbox: a task sent while offline or logged out is kept, then delivered
     5. Login protection with a cool-down after repeated failures
     6. Smart entry: understands #tags, !priority and @dates
     7. Duplicate detection before a task is added
     8. Search, filters and sorting that are saved in the page address
     9. Board view
    10. Bulk actions: add a whole list, complete or reopen everything shown
    11. Multi-step undo
    12. Live sync that notices changes made somewhere else
    13. Insights with charts by tag, priority and due date
    14. Export to CSV, JSON and calendar (.ics)
    15. API inspector: request log, response times, token and contract check
"""

from __future__ import annotations

import asyncio
import base64
import difflib
import html
import json
import os
import re
import statistics
import sys
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import altair as alt
import pandas as pd
import requests
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx
from streamlit.web import cli as streamlit_cli


async def run_streamlit() -> None:
    """Start Streamlit in the event loop that is running, and wait until it stops."""
    streamlit_cli.main(standalone_mode=False)
    await asyncio.gather(*(asyncio.all_tasks() - {asyncio.current_task()}))


# Started with "python my_frontend.py" or an editor's Run button? Hand over to
# Streamlit first, so the app opens in the browser instead of printing warnings.
if __name__ == "__main__" and get_script_run_ctx(suppress_warning=True) is None:
    sys.argv = ["streamlit", "run", __file__, *sys.argv[1:]]
    # Python's usual event loop on Windows has a bug: one connection that breaks at
    # the wrong moment stops the server from accepting any others. This loop does not.
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(run_streamlit())
    sys.exit()

# ---------------------------------------------------------------------------
# Settings. To use your own API, change the address and paths here, and the
# field names in to_task().
# ---------------------------------------------------------------------------

# 127.0.0.1 instead of localhost: on Windows, localhost can add 2 seconds per call.
API_URL = os.environ.get("TASK_API_URL", "http://127.0.0.1:8000").rstrip("/")
LOGIN_PATH = "/auth/token"
TASKS_PATH = "/tasks"
STATS_PATH = "/stats"

CONNECT_TIMEOUT = 1.5  # Seconds to wait for the backend to answer at all
READ_TIMEOUT = 10  # Seconds to wait for it to finish answering
READ_ATTEMPTS = 2

MAX_LOGIN_FAILURES = 5
LOGIN_COOLDOWN_SECONDS = 30
RECONNECT_EVERY_SECONDS = 3
SYNC_EVERY_SECONDS = 10
PAGE_SIZE = 50

PRIORITIES = ("High", "Medium", "Low")
PRIORITY_COLORS = {"High": "red", "Medium": "orange", "Low": "blue"}
TO_DO, DONE = "To do", "Done"
STATUSES = ("All", TO_DO, DONE)
NEWEST_FIRST, DUE_DATE = "Newest first", "Due date"
SORTS = (NEWEST_FIRST, "Oldest first", DUE_DATE, "Priority", "A to Z")

# Text that appears in more than one place
PAGE_TITLE = "My tasks"
AUTHOR = "Joshua Tamsen"
ADD_TASK = "Add task"
SESSION_ENDED = "Your session ended. Log in again to continue."
ERROR_ICON = ":material/error:"

# Chart colours that stay distinct for colour-blind readers, in light and dark mode.
DONE_COLOR = "#6b57e8"
TODO_COLOR = "#ea6a2e"

# LOOK: points and levels, to make finishing tasks more fun
POINTS = {"High": 30, "Medium": 20}  # Every other task is worth 10
POINTS_PER_LEVEL = 50
LEVELS = (
    "Getting started",
    "Warming up",
    "On a roll",
    "In the zone",
    "Unstoppable",
    "Legend",
)
CHEERS = ("Nice work!", "Boom, done!", "One less thing to do!", "You are on fire!")


# ---------------------------------------------------------------------------
# REQUIREMENT 5 and FEATURE 1: one safe way to call the API
# ---------------------------------------------------------------------------


class ApiError(Exception):
    """The API answered, but not with what was needed."""


class BackendDown(ApiError):
    """The backend could not be reached."""


class Unauthorized(ApiError):
    """The API rejected the token or the password (HTTP 401)."""


def explain_response(response: requests.Response) -> str:
    """Turn an error response into one readable sentence."""
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, list) and detail and isinstance(detail[0], dict):
        detail = detail[0].get("msg")  # FastAPI validation errors are a list
    return str(detail or f"The backend returned error {response.status_code}.")


def send_once(
    http: requests.Session,
    method: str,
    path: str,
    headers: dict[str, str],
    form: dict[str, str] | None,
    body: dict[str, Any] | None,
) -> requests.Response:
    """Send a request once. Every connection problem becomes an ApiError."""
    try:
        return http.request(
            method,
            f"{API_URL}{path}",
            headers=headers,
            data=form,
            json=body,
            timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
        )
    except requests.exceptions.ConnectionError as error:
        raise BackendDown(f"Cannot reach the backend at {API_URL}.") from error
    except requests.exceptions.Timeout as error:
        raise ApiError(
            "The backend took too long to answer. Check the list before trying again."
        ) from error
    except requests.exceptions.RequestException as error:
        raise ApiError(f"The request could not be sent: {error}") from error


def read_answer(path: str, response: requests.Response) -> Any:
    """Return the JSON of a successful answer, or raise an ApiError."""
    if response.status_code == 401:
        raise Unauthorized(explain_response(response))
    if not response.ok:
        raise ApiError(explain_response(response))
    try:
        return response.json()
    except ValueError as error:
        raise ApiError(f"{path} did not return JSON.") from error


def api_request(
    method: str,
    path: str,
    *,
    http: requests.Session,
    log: deque[dict[str, Any]],
    token: str | None = None,
    form: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
) -> Any:
    """Send one request and return the JSON answer, or raise an ApiError.

    Every login and task request in this app goes through here, so each one has a
    timeout, is logged, and has its connection errors handled by send_once().
    """
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    # Only reads are retried. Repeating a write could add the same task twice.
    attempts = READ_ATTEMPTS if method == "GET" else 1

    for attempt in range(1, attempts + 1):
        started = time.perf_counter()
        status = "No answer"
        try:
            response = send_once(http, method, path, headers, form, body)
            status = str(response.status_code)
        except BackendDown:
            if attempt == attempts:
                raise
            continue
        finally:
            log.appendleft(
                {
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Method": method,
                    "Path": path,
                    "Status": status,
                    "Milliseconds": round((time.perf_counter() - started) * 1000, 1),
                    "Attempt": attempt,
                }
            )
        if attempt == attempts or response.status_code < 500:
            return read_answer(path, response)

    raise ApiError("The request failed.")  # Not reachable: the loop always ends above


def call(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    """api_request() with the signed-in user's token."""
    state = st.session_state
    return api_request(
        method,
        path,
        http=state["http"],
        log=state["log"],
        token=state["token"],
        body=body,
    )


def backend_is_up() -> bool:
    """Any answer at all means the backend is running."""
    try:
        requests.get(f"{API_URL}/openapi.json", timeout=CONNECT_TIMEOUT)
    except requests.exceptions.RequestException:
        return False
    return True


# ---------------------------------------------------------------------------
# FEATURE 6: tasks, and the details stored inside their titles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    id: Any
    title: str  # Exactly as the API stores it
    text: str  # The title without #tags, !priority and @date
    tags: tuple[str, ...]
    priority: str | None
    due: date | None
    done: bool

    @property
    def overdue(self) -> bool:
        return not self.done and self.due is not None and self.due < date.today()

    @property
    def points(self) -> int:
        return POINTS.get(self.priority or "", 10)


def parse_date(word: str, today: date) -> date | None:
    """Understand today, tomorrow, friday, +3d and 2026-12-31."""
    word = word.lower()
    if word in ("today", "tomorrow"):
        return today + timedelta(days=int(word == "tomorrow"))
    days = (
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    )
    if word in days:
        return today + timedelta(days=(days.index(word) - today.weekday() - 1) % 7 + 1)
    if match := re.fullmatch(r"\+(\d{1,3})d", word):
        return today + timedelta(days=int(match[1]))
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", word):
        try:
            return date.fromisoformat(word)
        except ValueError:
            return None
    return None


def parse_title(
    title: str, today: date
) -> tuple[str, tuple[str, ...], str | None, date | None]:
    """Split a title into its text, tags, priority and due date."""
    words: list[str] = []
    tags: list[str] = []
    priority: str | None = None
    due: date | None = None
    for word in title.split():
        if re.fullmatch(r"#[^\W\d_][\w-]*", word):
            if word[1:].lower() not in tags:
                tags.append(word[1:].lower())
        elif word[0] == "!" and word[1:].capitalize() in PRIORITIES:
            priority = word[1:].capitalize()
        elif word[0] == "@" and (parsed := parse_date(word[1:], today)):
            due = parsed
        else:
            words.append(word)
    return " ".join(words), tuple(tags), priority, due


def build_title(
    title: str, priority: str | None = None, due: date | None = None, tags: str = ""
) -> str:
    """Combine what was typed with the form's other fields into one title.

    Relative dates are saved as real dates: "@tomorrow" must not move every day.
    """
    text, typed_tags, typed_priority, typed_due = parse_title(title, date.today())
    if not text:
        return ""
    extra = (re.sub(r"[^\w-]", "", word).lower() for word in re.split(r"[,\s]+", tags))
    all_tags = dict.fromkeys((*typed_tags, *(tag for tag in extra if tag)))
    parts = [text, *(f"#{tag}" for tag in all_tags)]
    if chosen := priority or typed_priority:
        parts.append(f"!{chosen.lower()}")
    if when := due or typed_due:
        parts.append(f"@{when.isoformat()}")
    return " ".join(parts)


def to_task(record: Any) -> Task:
    """Convert one API record. Change the field names here for a different API."""
    if not isinstance(record, dict) or not {"id", "title", "done"} <= record.keys():
        raise ApiError("The API's tasks need the fields id, title and done.")
    title = str(record["title"]).strip() or "Untitled"
    text, tags, priority, due = parse_title(title, date.today())
    return Task(
        record["id"], title, text or title, tags, priority, due, bool(record["done"])
    )


def load_data() -> tuple[list[Task], dict[str, int], float]:
    """FEATURE 2: fetch the tasks and the statistics at the same time."""
    state = st.session_state
    options = {"http": state["http"], "log": state["log"], "token": state["token"]}
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks_job = pool.submit(api_request, "GET", TASKS_PATH, **options)
        stats_job = pool.submit(api_request, "GET", STATS_PATH, **options)
        records, stats = tasks_job.result(), stats_job.result()
    elapsed_ms = (time.perf_counter() - started) * 1000

    if not isinstance(records, list):
        raise ApiError(f"{TASKS_PATH} should return a list of tasks.")
    if not isinstance(stats, dict) or not {"total", "done"} <= stats.keys():
        raise ApiError(f"{STATS_PATH} should return total and done.")
    return [to_task(record) for record in records], stats, elapsed_ms


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

FILTER_DEFAULTS: dict[str, Any] = {
    "search": "",
    "status": "All",
    "tags": [],
    "sort": NEWEST_FIRST,
}


def start_session() -> None:
    """Create everything the app remembers. The token starts as None: logged out."""
    state = st.session_state
    if "token" in state:
        return
    state["token"] = None
    state["username"] = None
    state["http"] = requests.Session()
    state["log"] = deque(maxlen=100)
    state["login_failures"] = 0
    state["login_locked_until"] = 0.0
    state["notice"] = None
    state["outbox_owner"] = None
    state["filters"] = read_filters_from_url()
    clear_workspace()


def clear_workspace() -> None:
    """Forget one user's data, so the next user never sees it."""
    state = st.session_state
    state["outbox"] = []
    state["similar"] = None
    state["undo"] = []
    state["activity"] = []
    state["messages"] = []
    state["snapshot"] = {}
    state["loaded_at"] = 0.0
    state["shown"] = PAGE_SIZE
    state["level"] = None
    state["just_finished"] = False
    state["glow"] = ("new", [])
    state.pop("ring", None)


def sign_out(notice: str | None = None) -> None:
    """End the session. With a notice (an expired token), unsent work is kept."""
    state = st.session_state
    outbox = state["outbox"] if notice else []
    owner = state["username"]
    clear_workspace()
    state["token"] = None
    state["username"] = None
    state["notice"] = notice
    state["outbox"] = outbox
    state["outbox_owner"] = owner if outbox else None
    if notice is None:
        state["filters"] = dict(FILTER_DEFAULTS)
        st.query_params.clear()


def tell(kind: str, text: str) -> None:
    """Queue a message, so that it survives the next rerun."""
    st.session_state["messages"].append((kind, text))


def show_messages() -> None:
    messages, st.session_state["messages"] = st.session_state["messages"], []
    for kind, text in messages:
        if kind == "error":
            st.error(plain(text), icon=ERROR_ICON)
        else:
            st.toast(plain(text), icon=":material/check_circle:")


def record(action: str, task: str) -> None:
    st.session_state["activity"].insert(
        0,
        {"Time": datetime.now().strftime("%H:%M:%S"), "Action": action, "Task": task},
    )


def plain(text: Any) -> str:
    """Escape Markdown symbols so that text appears exactly as it was typed."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|$:<>~&])", r"\\\1", str(text))


def count_of(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


# ---------------------------------------------------------------------------
# REQUIREMENT 1: login. FEATURE 5: login protection
# ---------------------------------------------------------------------------


def log_in(username: str, password: str) -> str | None:
    """Try to log in. Returns a message if it did not work."""
    state = st.session_state
    wait = state["login_locked_until"] - time.time()
    if wait > 0:
        return f"Too many failed attempts. Try again in {wait:.0f} seconds."
    if not username or not password:
        return "Enter your username and your password."

    try:
        answer = api_request(
            "POST",
            LOGIN_PATH,
            http=state["http"],
            log=state["log"],
            form={"username": username, "password": password},
        )
    except Unauthorized:
        state["login_failures"] += 1
        left = MAX_LOGIN_FAILURES - state["login_failures"]
        if left > 0:
            return f"Wrong username or password. {count_of(left, 'attempt')} left."
        state["login_failures"] = 0
        state["login_locked_until"] = time.time() + LOGIN_COOLDOWN_SECONDS
        return (
            f"Too many failed attempts. Try again in {LOGIN_COOLDOWN_SECONDS} seconds."
        )
    except BackendDown:
        return "Cannot reach the backend. Start it with: python Backend.py"
    except ApiError as error:
        return str(error)

    if not isinstance(answer, dict) or not answer.get("access_token"):
        return "The backend did not return an access token."

    # The token lives only in session state: not in the URL, a file or a cookie.
    state["token"] = str(answer["access_token"])
    state["username"] = username
    state["login_failures"] = 0
    state["notice"] = None
    if state["outbox_owner"] != username:
        state["outbox"] = []  # Never send one user's unsent tasks as another user
    state["outbox_owner"] = None
    return None


@st.fragment(run_every=RECONNECT_EVERY_SECONDS)
def show_backend_status() -> None:
    """Shows on the login page whether the backend is running, and keeps checking."""
    if backend_is_up():
        st.caption(":green[:material/check_circle:] The backend is running.")
    else:
        st.caption(
            f":red[:material/error:] Cannot reach the backend at {plain(API_URL)}. "
            "Start it with `python Backend.py`. This page keeps checking."
        )


def show_login_banner() -> None:
    """LOOK: a small to-do list that ticks itself off."""
    demo = (("Finish the essay", 30), ("Study for the quiz", 20), ("Call a friend", 10))
    rows = "".join(
        f'<div style="--i: {number}"><i></i><span>{name}</span><b>+{points}</b></div>'
        for number, (name, points) in enumerate(demo)
    )
    with st.container(key="banner_login"):
        st.html(f"""
<div class="tm-banner tm-enter"><div class="tm-text">
  <p class="tm-heading" role="heading" aria-level="1">
    <span style="--i: 0">Task</span> <span style="--i: 1">Manager</span></p>
  <p>Plan it. Do it. Tick it off. Then watch your level go up.</p>
  <div class="tm-demo" aria-hidden="true">{rows}</div>
</div></div>""")


def show_login() -> None:
    left, right = st.columns([5, 4], gap="large", vertical_alignment="center")
    with left:
        show_login_banner()
    with right:
        st.subheader("Welcome back")
        st.caption("Log in to see your tasks.")
        if st.session_state["notice"]:
            st.warning(st.session_state["notice"], icon=":material/lock_clock:")

        with st.form("login"):
            username = st.text_input(
                "Username", placeholder="admin or student", autocomplete="username"
            )
            password = st.text_input(
                "Password", type="password", autocomplete="current-password"
            )
            submitted = st.form_submit_button(
                "Log in",
                key="shine_login",
                type="primary",
                icon=":material/login:",
                width="stretch",
            )
        if submitted:
            problem = log_in(username.strip(), password)
            if problem is None:
                st.rerun()
            st.error(problem, icon=ERROR_ICON)
        show_backend_status()
        st.html(credit("login"))


# ---------------------------------------------------------------------------
# REQUIREMENT 5 and FEATURE 3: the backend is down, so reconnect by itself
# ---------------------------------------------------------------------------


@st.fragment(run_every=RECONNECT_EVERY_SECONDS)
def wait_for_backend() -> None:
    # The page has only just failed to connect? Then show it before trying again.
    if time.monotonic() - st.session_state["offline_since"] > 1 and backend_is_up():
        st.rerun()
    st.caption(
        f"Checking every {RECONNECT_EVERY_SECONDS} seconds. "
        f"Last checked at {datetime.now():%H:%M:%S}."
    )


def show_offline() -> None:
    st.session_state["offline_since"] = time.monotonic()
    st.title(PAGE_TITLE)
    st.error(
        f"**Cannot reach the backend at {plain(API_URL)}.**  \n"
        "Start it in a terminal with `python Backend.py`. "
        "This page reconnects by itself.",
        icon=":material/cloud_off:",
    )
    if waiting := len(st.session_state["outbox"]):
        st.info(
            f"{count_of(waiting, 'unsent task')} kept. "
            "Sending resumes when the backend is back.",
            icon=":material/outbox:",
        )
    wait_for_backend()


# ---------------------------------------------------------------------------
# Changing tasks
# ---------------------------------------------------------------------------


def set_done(task_id: Any, wanted: bool) -> None:
    """The API can only flip a task. If somebody else flipped it first, one call
    would undo their change, so check the answer and flip it back if needed."""
    path = f"{TASKS_PATH}/{task_id}"
    answer = call("PATCH", path)
    if isinstance(answer, dict) and bool(answer.get("done")) != wanted:
        call("PATCH", path)


def change_tasks(changes: list[tuple[Task, bool]], label: str) -> None:
    """Complete or reopen tasks, and remember how to undo it.

    Used as a button and checkbox callback, so it reports problems as messages.
    """
    finished: list[tuple[Any, bool, str]] = []
    try:
        for task, wanted in changes:
            set_done(task.id, wanted)
            finished.append((task.id, task.done, task.text))
            record("Completed" if wanted else "Reopened", task.text)
    except Unauthorized:
        sign_out(SESSION_ENDED)
        return
    except ApiError as error:
        tell("error", f"{len(finished)} of {len(changes)} changed. {error}")
    # FEATURE 11: undo works for single changes and for bulk changes
    if finished:
        st.session_state["undo"] = [*st.session_state["undo"], (label, finished)][-20:]
        tell("success", label + praise(changes[: len(finished)]))
        completed = [task.id for task, wanted in changes[: len(finished)] if wanted]
        st.session_state["glow"] = ("done", completed)


def praise(changes: list[tuple[Task, bool]]) -> str:
    """LOOK: a cheer and the points earned, if any task was completed."""
    points = sum(task.points for task, completed in changes if completed)
    if not points:
        return ""
    st.session_state["just_finished"] = True
    cheer = CHEERS[len(st.session_state["activity"]) % len(CHEERS)]
    return f". {cheer} +{points} points"


def toggle_from_checkbox(task: Task, key: str) -> None:
    wanted = bool(st.session_state[key])
    label = f"{'Completed' if wanted else 'Reopened'}: {task.text}"
    change_tasks([(task, wanted)], label)


def undo_last() -> None:
    """FEATURE 11: put the most recent change back."""
    label, finished = st.session_state["undo"].pop()
    try:
        for task_id, was_done, text in finished:
            set_done(task_id, was_done)
            record("Undone", text)
    except Unauthorized:
        sign_out(SESSION_ENDED)
    except ApiError as error:
        tell("error", f"Could not undo everything. {error}")
    else:
        tell("success", f"Undone: {label}")


# ---------------------------------------------------------------------------
# REQUIREMENT 4: adding tasks. FEATURES 4 and 7: outbox, duplicate detection
# ---------------------------------------------------------------------------


def find_similar(title: str, tasks: list[Task]) -> str | None:
    """FEATURE 7: find an open task that says nearly the same thing."""
    text = parse_title(title, date.today())[0].casefold()
    for task in tasks:
        other = task.text.casefold()
        ratio = difflib.SequenceMatcher(None, text, other).ratio()
        if not task.done and (text == other or (len(text) > 5 and ratio >= 0.88)):
            return task.text
    return None


def queue_from_form() -> None:
    """Runs first when "Add task" is pressed: put the task in the outbox."""
    state = st.session_state
    chosen = state["new_priority"]
    title = build_title(
        state["new_title"],
        None if chosen == "None" else chosen,
        state["new_due"],
        state["new_tags"],
    )
    if title:
        state["outbox"].append((title, False))
        state["similar"] = None
    else:
        tell("error", "Type what needs to be done first.")


def queue_from_list() -> None:
    """FEATURE 10: add one task per line."""
    lines = st.session_state["bulk_text"].splitlines()
    # Drop list markers such as "- ", "* " and "1. "
    cleaned = (re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line) for line in lines)
    titles = [title for line in cleaned if (title := build_title(line))]
    if titles:
        st.session_state["outbox"].extend((title, True) for title in titles)
    else:
        tell("error", "Write at least one task, one per line.")


def answer_similar(add_anyway: bool) -> None:
    title, _ = st.session_state["similar"]
    st.session_state["similar"] = None
    if add_anyway:
        st.session_state["outbox"].append((title, True))


def deliver(title: str) -> bool:
    """Send one task. False means that the API refused it, so it is not kept."""
    try:
        # REQUIREMENT 4: POST the new task to the API
        answer = call("POST", TASKS_PATH, body={"title": title})
    except (BackendDown, Unauthorized):
        raise  # Not refused: send_outbox() keeps it for later
    except ApiError as error:
        tell("error", f"“{title}” was not added. {error}")
        return False
    record("Added", parse_title(title, date.today())[0])
    if isinstance(answer, dict) and "id" in answer:
        kind, ids = st.session_state.get("glow", ("new", []))
        older = ids if kind == "new" else []
        st.session_state["glow"] = ("new", [*older, answer["id"]][-PAGE_SIZE:])
    return True


def send_outbox(tasks: list[Task]) -> None:
    """FEATURE 4: deliver waiting tasks. A task leaves the outbox only after the
    API has answered, so nothing is lost if the backend stops halfway."""
    state = st.session_state
    outbox: list[tuple[str, bool]] = state["outbox"]
    if not outbox:
        return

    total = len(outbox)
    added: list[str] = []
    progress = st.empty()
    while outbox:
        if total > 1:
            progress.progress((total - len(outbox)) / total, "Adding tasks...")
        title, checked = outbox[0]
        similar = None if checked else find_similar(title, tasks)
        if similar:
            state["similar"] = (title, similar)
        else:
            # If the connection drops, main() reconnects or asks for a login, and
            # this runs again. The task may have been saved just before the drop,
            # so from now on it must be checked for a duplicate.
            outbox[0] = (title, False)
            if deliver(title):
                added.append(parse_title(title, date.today())[0])
        outbox.pop(0)
    progress.empty()

    if added:
        many = f"Added {len(added)} tasks"
        tell("success", many if len(added) > 1 else f"Added: {added[0]}")
        st.rerun()


def show_add_form() -> None:
    """REQUIREMENT 4: the form that adds a task."""
    with st.form("add_task", clear_on_submit=True):
        st.text_input(
            "New task",
            key="new_title",
            max_chars=200,
            placeholder="Finish the essay #school !high @friday",
            help="Shortcuts: #tag, !high, !medium, !low, and @today, @tomorrow, "
            "@friday, @+3d or @2026-12-31.",
        )
        first, second, third, fourth = st.columns(4, vertical_alignment="bottom")
        first.selectbox("Priority", ["None", *PRIORITIES], key="new_priority")
        second.date_input(DUE_DATE, value=None, key="new_due")
        third.text_input("Tags", key="new_tags", placeholder="school, urgent")
        fourth.form_submit_button(
            ADD_TASK,
            key="shine_add",
            type="primary",
            icon=":material/add:",
            width="stretch",
            on_click=queue_from_form,
        )

    if st.session_state["similar"]:
        title, similar = st.session_state["similar"]
        with st.container(border=True):
            st.markdown(
                f":orange[:material/content_copy:] **{plain(title)}** looks like a "
                f"task you already have: **{plain(similar)}**"
            )
            with st.container(horizontal=True):
                st.button(
                    "Add it anyway",
                    icon=":material/add:",
                    on_click=answer_similar,
                    args=(True,),
                )
                st.button("Do not add", on_click=answer_similar, args=(False,))


# ---------------------------------------------------------------------------
# FEATURE 8: search, filters and sorting, saved in the page address
# ---------------------------------------------------------------------------


def read_filters_from_url() -> dict[str, Any]:
    params = st.query_params
    filters = dict(FILTER_DEFAULTS)
    filters["search"] = params.get("search", "")
    filters["tags"] = params.get_all("tags")
    if params.get("status") in STATUSES:
        filters["status"] = params["status"]
    if params.get("sort") in SORTS:
        filters["sort"] = params["sort"]
    return filters


def write_filters_to_url(filters: dict[str, Any]) -> None:
    params = {k: v for k, v in filters.items() if v and v != FILTER_DEFAULTS[k]}
    wanted = {k: v if isinstance(v, list) else [v] for k, v in params.items()}
    if wanted != {key: st.query_params.get_all(key) for key in st.query_params}:
        st.query_params.from_dict(params)


def clear_filters() -> None:
    for name, value in FILTER_DEFAULTS.items():
        st.session_state[f"filter_{name}"] = value


def sort_tasks(tasks: list[Task], order: str) -> list[Task]:
    if order == NEWEST_FIRST:
        return tasks[::-1]
    if order == DUE_DATE:
        return sorted(tasks, key=lambda task: (task.due is None, task.due or date.max))
    if order == "Priority":
        rank = {name: number for number, name in enumerate(PRIORITIES)}
        return sorted(tasks, key=lambda task: rank.get(task.priority or "", 9))
    if order == "A to Z":
        return sorted(tasks, key=lambda task: task.text.casefold())
    return tasks


def show_filters(tasks: list[Task]) -> list[Task]:
    """Draw the filter bar and return the matching tasks in order."""
    state = st.session_state
    all_tags = sorted({tag for task in tasks for tag in task.tags})
    # Streamlit forgets widgets that were not on screen (the login page, for
    # example), so their values are restored from the saved filters.
    for name, value in state["filters"].items():
        state.setdefault(f"filter_{name}", value)
    state["filter_tags"] = [tag for tag in state["filter_tags"] if tag in all_tags]

    first, second, third, fourth = st.columns([3, 2, 2, 2], vertical_alignment="bottom")
    search = first.text_input(
        "Search",
        key="filter_search",
        placeholder="Find a task",
        icon=":material/search:",
    )
    status = second.selectbox("Status", STATUSES, key="filter_status")
    tags = third.multiselect(
        "Tags",
        all_tags,
        key="filter_tags",
        placeholder="Any tag" if all_tags else "No tags yet",
        disabled=not all_tags,
    )
    order = fourth.selectbox("Sort by", SORTS, key="filter_sort")

    state["filters"] = {"search": search, "status": status, "tags": tags, "sort": order}
    write_filters_to_url(state["filters"])

    words = search.casefold().split()
    matching = [
        task
        for task in tasks
        if all(word in task.title.casefold() for word in words)
        and (status == "All" or task.done == (status == DONE))
        and (not tags or set(tags) & set(task.tags))
    ]
    return sort_tasks(matching, order)


# ---------------------------------------------------------------------------
# LOOK: the banner, levels and achievements
# ---------------------------------------------------------------------------

# Streamlit has no gradient banner or animations of its own, so these are CSS. It only
# styles the "tm-" classes below and containers that this file gave a key: Streamlit
# turns key="banner" into the class "st-key-banner". \3c means "<": Streamlit's safety
# filter drops a stylesheet that contains that symbol.
LOOK_STYLE = """
@property --tm-part { syntax: "\\3c number>"; inherits: true; initial-value: 0; }
@property --tm-number { syntax: "\\3c integer>"; inherits: true; initial-value: 0; }
[class*="st-key-banner"] {
  position: relative; isolation: isolate; overflow: hidden; border-radius: 1.4rem;
  background: linear-gradient(115deg, #4f3bd8, #8a3ccf 55%, #c7365f);
}
[class*="st-key-banner"]::before, [class*="st-key-banner"]::after {
  content: ""; position: absolute; z-index: -1; width: 34rem; height: 34rem;
  border-radius: 50%; top: -16rem; left: 38%;
  background: radial-gradient(circle, rgba(41,98,255,.6), transparent 68%);
}
[class*="st-key-banner"]::after { top: 0; left: -8rem;
  background: radial-gradient(circle, rgba(226,40,120,.5), transparent 68%); }
.tm-banner { display: flex; flex-wrap: wrap; gap: 1.5rem; align-items: center;
  justify-content: space-between; padding: 1.75rem 2rem; color: #fff; }
.tm-banner p { margin: 0; color: #fff; }
.tm-text { flex: 1 1 18rem; }
.tm-heading { font-size: clamp(1.6rem, 4vw, 2.4rem); font-weight: 800;
  line-height: 1.2; padding: .3rem 0; }
.tm-heading span { display: inline-block; }
.tm-level { max-width: 24rem; margin-top: 1rem; font-size: .9rem; font-weight: 600; }
.tm-track { height: .6rem; margin-top: .4rem; border-radius: 1rem;
  background: rgba(255,255,255,.28); overflow: hidden; }
.tm-fill { width: calc(var(--to) * 1%); height: 100%; border-radius: 1rem;
  background: #ffd166; }
.tm-ring { --tm-part: var(--to); --tm-number: var(--to); width: 7.5rem; height: 7.5rem;
  border-radius: 50%; display: grid; place-items: center; background:
  conic-gradient(#ffd166 calc(var(--tm-part) * 1%), rgba(255,255,255,.28) 0); }
.tm-ring div { width: 5.7rem; height: 5.7rem; border-radius: 50%; display: grid;
  place-content: center; text-align: center; background: #57289a; font-size: .8rem; }
.tm-ring strong { display: block; font-size: 1.5rem; line-height: 1.2;
  counter-reset: tm var(--tm-number); }
.tm-ring strong::before { content: counter(tm) "%"; }
.tm-demo { display: grid; gap: .6rem; max-width: 24rem; margin-top: 1.4rem; }
.tm-demo div { display: flex; align-items: center; gap: .75rem; padding: .6rem 1rem;
  border-radius: 1rem; background: rgba(0,0,0,.24); }
.tm-demo i { width: 1.3rem; height: 1.3rem; flex: none; border-radius: 50%;
  box-shadow: inset 0 0 0 2px rgba(255,255,255,.75); }
.tm-demo i::before { content: "\\2713"; display: grid; place-items: center; height: 100%;
  border-radius: 50%; background: #ffd166; color: #3b1d6e; font: 800 .8rem sans-serif; }
.tm-demo span { background: linear-gradient(#fff, #fff) 0 55% / 100% 2px no-repeat; }
.tm-demo b { margin-left: auto; color: #ffd166; }
[class*="st-key-row_"], [class*="st-key-card_"], .st-key-metrics > * {
  transition: transform .2s ease, filter .2s ease; }
.stApp { isolation: isolate; }  /* Keeps the background in front of the page colour */
.stAppHeader { background: transparent; backdrop-filter: blur(8px); }
.tm-sky, .tm-night { position: fixed; inset: 0; z-index: -1; overflow: hidden;
  pointer-events: none; }
.tm-sky::before { content: ""; position: absolute; inset: -3rem; opacity: .5;
  background: radial-gradient(circle, rgba(111,92,240,.5) 1px, transparent 1.6px)
  0 0 / 2rem 2rem; mask-image: linear-gradient(200deg, #000, transparent 65%); }
.tm-sky b, .tm-night b { position: absolute; width: min(60rem, 150vw);
  aspect-ratio: 1;
  border-radius: 50%; }
.tm-sky b:nth-child(1) { top: -28rem; right: -14rem;
  background: radial-gradient(circle, rgba(91,69,224,.17), transparent 66%); }
.tm-sky b:nth-child(2) { bottom: -30rem; left: 8rem;
  background: radial-gradient(circle, rgba(226,40,120,.12), transparent 66%); }
.tm-sky b:nth-child(3) { bottom: -26rem; right: -18rem;
  background: radial-gradient(circle, rgba(41,98,255,.14), transparent 66%); }
.tm-bold::before { opacity: 1; }
.tm-bold b { scale: 1.3; }
.tm-sky i { position: absolute; bottom: -4rem; left: calc(var(--x) * 1%);
  width: calc(var(--size) * 1rem); height: calc(var(--size) * 1rem); opacity: .55;
  display: grid; place-items: center; border: 2px solid rgba(111,92,240,.6);
  color: rgba(111,92,240,.9); font: 800 calc(var(--size) * .55rem) sans-serif;
  transform: translateY(calc(var(--y) * -1vh)) rotate(-10deg); }
.tm-sky i.tm-check { border-radius: 50%; }
.tm-sky i.tm-check::before { content: "\\2713"; }
.tm-sky i.tm-box { border-radius: .5rem; border-color: rgba(226,40,120,.5); }
.tm-sky i.tm-dot { border: 0; border-radius: 50%; background: rgba(41,98,255,.4); }
/* Lets the stars fill the whole sidebar instead of the small box they are drawn in */
.st-key-night.st-key-night > *, .stSidebar [data-testid="stSidebarContent"] {
  position: static; }
.tm-night { position: absolute; }
.tm-night b { width: 26rem; }
.tm-night b:nth-child(1) { top: -9rem; left: -11rem;
  background: radial-gradient(circle, rgba(143,124,255,.42), transparent 66%); }
.tm-night b:nth-child(2) { bottom: -8rem; right: -12rem;
  background: radial-gradient(circle, rgba(226,40,120,.34), transparent 66%); }
.tm-night i { position: absolute; left: calc(var(--x) * 1%); top: calc(var(--y) * 1%);
  width: 3px; height: 3px; border-radius: 50%; background: #fff; opacity: .5;
  box-shadow: 0 0 6px 1px rgba(200,190,255,.8); }
.tm-night u { position: absolute; top: 0; right: 0; width: 2px; height: 34%; opacity: 0;
  background: linear-gradient(transparent, #b9adff, transparent); }
.tm-credit { font-size: .85rem; opacity: .8; }
.tm-credit-login { position: fixed; left: 1.5rem; bottom: 1rem; }
.tm-credit-side { position: absolute; left: 1.5rem; bottom: 1rem; }
/* The sidebar shows the name while it is open. When it is closed, the page does. */
.stApp:has(.stSidebar:is([data-collapsed="false"], [aria-expanded="true"]))
  .tm-credit-page { display: none; }
/* A small screen has no free corner, so there the name comes after the form */
@media (max-width: 40rem), (max-height: 36rem) {
  .tm-credit-login { position: static; } }
@media (max-height: 30rem) { .tm-credit-side { display: none; } }
.st-key-online p::after { content: ""; display: inline-block; width: .55rem;
  height: .55rem; margin-left: .6rem; border-radius: 50%; background: #7ee2b0; }
"""

# Nothing here moves for people who turned off animations on their computer.
# "backwards" lets an element go back to normal afterwards, so it can react to the
# mouse. A later child of a list starts a little later, which makes a wave.
MOTION_STYLE = """
@media (prefers-reduced-motion: no-preference) {
  [class*="st-key-banner"]::before { animation: tm-drift 14s ease-in-out infinite; }
  [class*="st-key-banner"]::after { animation: tm-drift 18s ease-in-out infinite reverse; }
  .tm-enter .tm-heading span { animation: tm-word .7s cubic-bezier(.2,.8,.2,1) backwards;
    animation-delay: calc(var(--i) * .12s); }
  .tm-ring { animation: tm-count 1.4s cubic-bezier(.2,.8,.2,1) backwards; }
  .tm-fill { animation: tm-grow 1.4s cubic-bezier(.2,.8,.2,1) backwards; }
  .tm-demo div { animation: tm-rise .5s ease-out backwards;
    animation-delay: calc(var(--i) * .15s); }
  .tm-demo i::before { animation: tm-tick .45s cubic-bezier(.3,1.7,.6,1) backwards;
    animation-delay: calc(1s + var(--i) * .8s); }
  .tm-demo span { animation: tm-strike .4s ease-out backwards;
    animation-delay: calc(1.2s + var(--i) * .8s); }
  .tm-demo b { animation: tm-points .6s cubic-bezier(.3,1.7,.6,1) backwards;
    animation-delay: calc(1.3s + var(--i) * .8s); }

  .tm-sky::before { animation: tm-grid 9s linear infinite; }
  .tm-sky b:nth-child(1) { animation: tm-sail 26s ease-in-out infinite; }
  .tm-sky b:nth-child(2) { animation: tm-sail 34s ease-in-out infinite reverse; }
  .tm-sky b:nth-child(3) { animation: tm-sail 30s ease-in-out -12s infinite; }
  .tm-sky i { animation: tm-float calc(var(--time) * 1s) linear infinite;
    animation-delay: calc(var(--time) * var(--y) * -.01s); }
  .tm-night b:nth-child(1) { animation: tm-drift 16s ease-in-out infinite; }
  .tm-night b:nth-child(2) { animation: tm-drift 21s ease-in-out infinite reverse; }
  .tm-night i { animation: tm-twinkle calc(var(--time) * 1s) ease-in-out infinite;
    animation-delay: calc(var(--time) * var(--y) * -.03s); }
  .tm-night u { opacity: 1; animation: tm-glint 7s ease-in-out infinite; }
  .st-key-side > * { animation: tm-slide .6s cubic-bezier(.2,.8,.2,1) backwards;
    animation-delay: var(--tm-wait, 0s); }

  .st-key-metrics > *, [class*="st-key-row_"],
  [class*="st-key-card_"] { animation: tm-rise .5s ease-out backwards;
    animation-delay: var(--tm-wait, 0s); }
  :is(.st-key-metrics, .st-key-rows, .st-key-side, [class*="st-key-board_"])
    > :nth-child(2) { --tm-wait: .07s; }
  :is(.st-key-metrics, .st-key-rows, .st-key-side, [class*="st-key-board_"])
    > :nth-child(3) { --tm-wait: .14s; }
  :is(.st-key-metrics, .st-key-rows, .st-key-side, [class*="st-key-board_"])
    > :nth-child(4) { --tm-wait: .21s; }
  :is(.st-key-metrics, .st-key-rows, .st-key-side, [class*="st-key-board_"])
    > :nth-child(n+5) { --tm-wait: .28s; }
  .st-key-metrics > :hover, [class*="st-key-card_"]:hover { transform: translateY(-4px);
    filter: drop-shadow(0 8px 14px rgba(91,69,224,.28)); }
  [class*="st-key-row_"]:hover { transform: translateX(6px); }
  [class*="st-key-reached_"] { animation: tm-pop .6s cubic-bezier(.3,1.7,.6,1) backwards;
    animation-delay: .35s; }
  [class*="st-key-chart_"] { animation: tm-wipe 1s cubic-bezier(.3,.7,.2,1) backwards; }

  [class*="st-key-shine_"] button { position: relative; overflow: hidden;
    transition: transform .15s ease; }
  [class*="st-key-shine_"] button:hover { transform: scale(1.02); }
  [class*="st-key-shine_"] button:active { transform: scale(.97); }
  [class*="st-key-shine_"] button::after { content: ""; position: absolute; inset: 0;
    transform: translateX(-120%); pointer-events: none; background: linear-gradient(
    100deg, transparent 30%, rgba(255,255,255,.45) 50%, transparent 70%); }
  [class*="st-key-shine_"] button:hover::after { transform: translateX(120%);
    transition: transform .7s ease; }
  .st-key-online p::after { animation: tm-pulse 2.4s ease-out infinite; }
}
@keyframes tm-grid { to { transform: translate(2rem, 2rem); } }
@keyframes tm-sail { 33% { transform: translate(-14rem, 9rem) scale(1.15); }
  66% { transform: translate(9rem, -7rem) scale(.9); } }
@keyframes tm-float { from { transform: translateY(0) rotate(-14deg); opacity: 0; }
  12%, 80% { opacity: .55; }
  to { transform: translateY(-115vh) rotate(14deg); opacity: 0; } }
@keyframes tm-twinkle { 50% { opacity: .08; transform: scale(.5); } }
@keyframes tm-glint { from { transform: translateY(-100%); }
  60%, to { transform: translateY(300%); } }
@keyframes tm-slide { from { opacity: 0; transform: translateX(-1.5rem); } }
@keyframes tm-drift { 50% { transform: translate(9rem, 5rem) scale(1.25); } }
@keyframes tm-word { from { opacity: 0; transform: translateY(1.2rem); filter: blur(6px); } }
@keyframes tm-count { from { --tm-part: var(--from); --tm-number: var(--from); } }
@keyframes tm-grow { from { width: calc(var(--from) * 1%); } }
@keyframes tm-rise { from { opacity: 0; transform: translateY(1rem); } }
@keyframes tm-tick { from { opacity: 0; transform: scale(.2) rotate(-40deg); } }
@keyframes tm-pop { from { opacity: 0; transform: scale(.85); } }
@keyframes tm-strike { from { background-size: 0 2px; } }
@keyframes tm-points { from { opacity: 0; transform: translateY(.8rem) scale(.6); } }
@keyframes tm-wipe { from { clip-path: inset(0 100% 0 0); } to { clip-path: inset(0); } }
@keyframes tm-pulse { from { box-shadow: 0 0 0 0 rgba(126,226,176,.6); }
  70%, to { box-shadow: 0 0 0 .6rem rgba(126,226,176,0); } }
@keyframes tm-done { 0% { background: rgba(46,190,120,.45); transform: scale(1.02); } }
@keyframes tm-new { 0% { background: rgba(111,92,240,.45); transform: scale(1.02); } }
"""


def animations_on() -> bool:
    """The switch in the sidebar. "animate_saved" keeps the choice on other pages."""
    state = st.session_state
    return bool(state.get("animate", state.get("animate_saved", True)))


def apply_style() -> None:
    """LOOK: add the CSS. The rows that changed last get a short glow."""
    st.html(f"<style>{LOOK_STYLE}</style>")
    if not animations_on():
        return
    st.html(f"<style>{MOTION_STYLE}</style>")
    glow, ids = st.session_state.get("glow", ("new", []))
    rows = ", ".join(f".st-key-{css_name(f'row_{task_id}')}" for task_id in ids)
    if rows:
        st.html(
            "<style>@media (prefers-reduced-motion: no-preference) { "
            f"{rows} {{ animation: tm-rise .5s backwards, tm-{glow} 1.6s ease-out; }} }}"
            "</style>"
        )


def show_sky(bold: bool) -> None:
    """LOOK: soft light behind the page. The login page also has floating shapes."""
    shapes = ""
    for number in range(16 if bold else 0):
        # These steps spread the shapes out without any that look alike side by side
        x, y, time_up = number * 37 % 100, number * 29 % 100, 16 + number * 5 % 13
        kind, size = (
            ("tm-check", "tm-box", "tm-dot")[number % 3],
            1 + number * 3 % 5 / 2,
        )
        look = f"--x: {x}; --y: {y}; --time: {time_up}; --size: {size}"
        shapes += f'<i class="{kind}" style="{look}"></i>'
    with st.container(key="sky"):
        st.html(
            f'<div class="tm-sky {"tm-bold" if bold else ""}" aria-hidden="true">'
            f"<b></b><b></b><b></b>{shapes}</div>"
        )


def credit(place: str) -> str:
    """The copyright line, for the "login", "side" or "page" corner."""
    return f'<div class="tm-credit tm-credit-{place}">&copy; {AUTHOR}</div>'


def show_night_sky() -> None:
    """LOOK: stars in the sidebar, a glint of light along its edge, and the author."""
    # Below the text, so that no star sits on top of a word
    stars = "".join(
        f'<i style="--x: {number * 41 % 97}; --y: {34 + number * 23 % 63}; '
        f'--time: {3 + number % 4}"></i>'
        for number in range(1, 19)
    )
    with st.container(key="night"):
        st.html(
            f'<div class="tm-night" aria-hidden="true"><b></b><b></b>{stars}<u></u></div>'
            + credit("side")
        )


def css_name(key: str) -> str:
    """The class name that Streamlit makes from a key."""
    return re.sub(r"[^a-zA-Z0-9_-]", "-", key.strip())


def ring_start(percent: int, fill: int) -> tuple[int, int]:
    """Where the ring and the level bar start moving from: their previous values.

    The answer stays the same until a value changes. Otherwise every click on the
    page would play the animation again.
    """
    state = st.session_state
    before = state.get("ring", (0, 0, 0, 0))
    if before[2:] != (percent, fill):
        state["ring"] = before = (*before[2:], percent, fill)
    return before[0], before[1]


def get_level(tasks: list[Task]) -> tuple[int, str, int]:
    """The level number, its name, and the points earned inside that level."""
    points = sum(task.points for task in tasks if task.done)
    level, inside = divmod(points, POINTS_PER_LEVEL)
    return level + 1, LEVELS[min(level, len(LEVELS) - 1)], inside


def greeting(hour: int) -> str:
    if hour < 5 or hour >= 22:
        return "Working late"
    if hour < 12:
        return "Good morning"
    return "Good afternoon" if hour < 18 else "Good evening"


def status_line(tasks: list[Task]) -> str:
    """One encouraging sentence about what to do next."""
    todo = [task for task in tasks if not task.done]
    overdue = sum(task.overdue for task in todo)
    today = sum(task.due == date.today() for task in todo)
    if not tasks:
        return "A fresh start. Add your first task below."
    if not todo:
        return "Everything is done. Go enjoy your day!"
    if overdue:
        return f"{count_of(overdue, 'task')} overdue. Start there and breathe easier."
    if today:
        return f"{count_of(today, 'task')} due today. You can do this."
    return f"{count_of(len(todo), 'task')} to go. Pick one and get rolling."


def show_banner(tasks: list[Task]) -> None:
    """LOOK: the greeting, the level and how much of the list is done."""
    name = str(st.session_state["username"])
    hello = f"{greeting(datetime.now().hour)}, {name[:1].upper()}{name[1:]}"
    percent = round(100 * sum(task.done for task in tasks) / max(len(tasks), 1))
    level, title, points = get_level(tasks)
    fill = 100 * points // POINTS_PER_LEVEL
    ring_from, fill_from = ring_start(percent, fill)
    today = date.today()
    # html.escape() keeps a name with symbols in it from being read as HTML
    words = " ".join(
        f'<span style="--i: {number}">{html.escape(word)}</span>'
        for number, word in enumerate(hello.split())
    )
    with st.container(key="banner"):
        st.html(f"""
<div class="tm-banner {"" if ring_from or fill_from else "tm-enter"}">
  <div class="tm-text">
    <p>{today:%A}, {today.day} {today:%B %Y}</p>
    <p class="tm-heading" role="heading" aria-level="1">{words}</p>
    <p>{status_line(tasks)}</p>
    <div class="tm-level">Level {level}: {title} ({points} of {POINTS_PER_LEVEL} points)
      <div class="tm-track">
        <div class="tm-fill" style="--from: {fill_from}; --to: {fill}"></div>
      </div>
    </div>
  </div>
  <div class="tm-ring" role="img" aria-label="{percent}% done"
    style="--from: {ring_from}; --to: {percent}"><div><strong></strong>done</div></div>
</div>""")


def celebrate(tasks: list[Task]) -> None:
    """LOOK: balloons for an empty to-do list, and a message for a new level."""
    state = st.session_state
    level, title, _ = get_level(tasks)
    # get(), so that a page that was open before an update of this file still works
    if state.get("just_finished"):
        state["just_finished"] = False
        if animations_on() and all(task.done for task in tasks):
            st.balloons()
        if level > (state.get("level") or level):
            tell("success", f"Level up! You reached level {level}: {title}")
    state["level"] = level


def show_achievements(tasks: list[Task]) -> None:
    """LOOK: small goals that light up when they are reached."""
    done = [task for task in tasks if task.done]
    goals = [
        ("flag", "First win", "Complete a task", len(done) >= 1),
        ("back_hand", "High five", "Complete 5 tasks", len(done) >= 5),
        ("bolt", "Halfway there", "Finish half the list", 2 * len(done) >= len(tasks)),
        ("trophy", "Big one", "Complete a high priority task", has_high(done)),
        ("alarm_on", "On time", "Have nothing overdue", not has_overdue(tasks)),
        ("rocket_launch", "Clean slate", "Finish every task", len(done) == len(tasks)),
    ]
    st.subheader(f"Achievements: {sum(goal[3] for goal in goals)} of {len(goals)}")
    for number, column in enumerate(st.columns(3) + st.columns(3)):
        icon, name, how, reached = goals[number]
        color, status = ("violet", "Reached") if reached else ("gray", "Not yet")
        key = f"{'reached' if reached else 'locked'}_{number}"
        with column.container(border=True, key=key):
            st.markdown(
                f"### :{color}[:material/{icon if reached else 'lock'}:] {name}"
            )
            st.markdown(f"{how}  \n:{color}-badge[{status}]")


def has_high(tasks: list[Task]) -> bool:
    return any(task.priority == "High" for task in tasks)


def has_overdue(tasks: list[Task]) -> bool:
    return any(task.overdue for task in tasks)


# ---------------------------------------------------------------------------
# REQUIREMENTS 2 and 3: metrics and the task list
# ---------------------------------------------------------------------------


def show_metrics(tasks: list[Task], stats: dict[str, int]) -> None:
    """REQUIREMENT 2: metric cards. Totals come from the API's /stats."""
    total, done = stats["total"], stats["done"]
    overdue = sum(task.overdue for task in tasks)
    cards = {
        ":violet[:material/list_alt:] Total tasks": total,
        ":green[:material/task_alt:] Completed": done,
        ":orange[:material/hourglass_top:] Still to do": total - done,
        ":red[:material/alarm:] Overdue": overdue,
    }
    # One row that wraps on a phone
    with st.container(horizontal=True, key="metrics"):
        for label, value in cards.items():
            st.metric(label, value, border=True)


def describe_due(task: Task) -> str:
    assert task.due is not None
    days = (task.due - date.today()).days
    if days in (-1, 0, 1):
        return {-1: "Yesterday", 0: "Today", 1: "Tomorrow"}[days]
    if 1 < days < 7:
        return f"{task.due:%A}"
    return f"{task.due.day} {task.due:%b %Y}"


def badges(task: Task) -> str:
    """The status, priority, due date and tags as coloured labels."""
    parts = [
        ":green-badge[:material/check: Done]"
        if task.done
        else ":gray-badge[:material/circle: To do]"
    ]
    if task.priority:
        parts.append(f":{PRIORITY_COLORS[task.priority]}-badge[{task.priority}]")
    if task.due:
        color = "red" if task.overdue else "gray"
        word = "Overdue: " if task.overdue else ""
        parts.append(
            f":{color}-badge[:material/event: {word}{plain(describe_due(task))}]"
        )
    parts += [f":violet-badge[{plain(tag)}]" for tag in task.tags]
    return " ".join(parts)


def show_row(task: Task, position: int, row_key: str) -> None:
    """One task in the list, with a checkbox and its status."""
    key = f"list_{position}_{task.id}"
    st.session_state[key] = task.done  # Always show what the API says
    with st.container(
        border=True, horizontal=True, vertical_alignment="center", key=row_key
    ):
        text = plain(task.text)
        st.checkbox(
            f"~~{text}~~" if task.done else text,
            key=key,
            on_change=toggle_from_checkbox,
            args=(task, key),
            width="stretch",
        )
        st.markdown(badges(task), width="content")


def show_list(tasks: list[Task], everything: list[Task]) -> None:
    """REQUIREMENT 3: every task with its status."""
    todo = [task for task in tasks if not task.done]
    done = [task for task in tasks if task.done]
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(f"**{count_of(len(tasks), 'task')}** shown", width="stretch")
        # FEATURE 10: bulk actions on everything that matches the filters
        st.button(
            "Complete all shown",
            icon=":material/done_all:",
            disabled=not todo,
            on_click=change_tasks,
            args=(
                [(task, True) for task in todo],
                f"Completed {count_of(len(todo), 'task')}",
            ),
        )
        st.button(
            "Reopen all shown",
            icon=":material/restart_alt:",
            disabled=not done,
            on_click=change_tasks,
            args=(
                [(task, False) for task in done],
                f"Reopened {count_of(len(done), 'task')}",
            ),
        )
        undo = st.session_state["undo"]
        st.button(
            "Undo",
            icon=":material/undo:",
            disabled=not undo,
            help=plain(undo[-1][0]) if undo else "Nothing to undo",
            on_click=undo_last,
        )

    if not everything:
        st.info("No tasks yet. Add your first one above.", icon=":material/edit_note:")
        return
    if not tasks:
        st.info("No tasks match these filters.", icon=":material/filter_alt_off:")
        st.button("Clear filters", on_click=clear_filters)
        return

    shown = st.session_state["shown"]
    ids = [task.id for task in tasks[:shown]]
    with st.container(key="rows"):
        for position, task in enumerate(tasks[:shown]):
            repeated = task.id in ids[:position]  # Not every API has unique ids
            show_row(task, position, f"row_{task.id}{f'_{position}' * repeated}")
    if len(tasks) > shown and st.button(f"Show {PAGE_SIZE} more"):
        st.session_state["shown"] = shown + PAGE_SIZE
        st.rerun()


def show_card(task: Task, key: str) -> None:
    """One task on the board, with a button that moves it to the other column."""
    action, past, icon = "Complete", "Completed", ":material/check:"
    if task.done:
        action, past, icon = "Reopen", "Reopened", ":material/undo:"
    with st.container(border=True, key=f"card_{key}"):
        st.markdown(f"**{plain(task.text)}**")
        st.markdown(badges(task))
        st.button(
            action,
            key=key,
            icon=icon,
            on_click=change_tasks,
            args=([(task, not task.done)], f"{past}: {task.text}"),
        )


def show_board(tasks: list[Task]) -> None:
    """FEATURE 9: the same tasks as cards in two columns."""
    columns = st.columns(2, gap="medium")
    for column, title in zip(columns, (TO_DO, DONE), strict=True):
        cards = [task for task in tasks if task.done == (title == DONE)]
        with column, st.container(border=True, key=f"board_{title == DONE:d}"):
            icon = "green[:material/task_alt:]"
            if title == TO_DO:
                icon = "orange[:material/hourglass_top:]"
            st.subheader(f":{icon} {title} ({len(cards)})")
            if not cards:
                st.caption("Nothing here.")
            for position, task in enumerate(cards[:PAGE_SIZE]):
                show_card(task, f"board_{position}_{task.id}")
            if len(cards) > PAGE_SIZE:
                st.caption(f"{len(cards) - PAGE_SIZE} more. Use the filters to narrow.")


# ---------------------------------------------------------------------------
# FEATURE 13: insights
# ---------------------------------------------------------------------------


def due_group(task: Task) -> str:
    if task.due is None:
        return "No date"
    days = (task.due - date.today()).days
    if days < 0:
        return "Past"
    if days == 0:
        return "Today"
    return "Next 7 days" if days <= 7 else "Later"


def show_breakdown(
    title: str, groups: list[tuple[str, bool]], order: list[str]
) -> None:
    """One bar per group, split into completed and to do."""
    st.subheader(title)
    frame = pd.DataFrame(groups, columns=["Group", "Done"])
    frame["Status"] = frame["Done"].map({True: "Completed", False: TO_DO})
    counts = frame.groupby(["Group", "Status"]).size().reset_index(name="Tasks")
    chart = (
        alt.Chart(counts)
        .mark_bar(size=18, cornerRadius=5)
        .encode(
            x=alt.X("Tasks:Q", title="Tasks", axis=alt.Axis(format="d", tickMinStep=1)),
            y=alt.Y("Group:N", title=None, sort=order, axis=alt.Axis(labelLimit=160)),
            color=alt.Color(
                "Status:N",
                title=None,
                scale=alt.Scale(
                    domain=["Completed", TO_DO], range=[DONE_COLOR, TODO_COLOR]
                ),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=["Group:N", "Status:N", "Tasks:Q"],
        )
        .properties(height=36 * counts["Group"].nunique() + 90)
    )
    with st.container(key=f"chart_{title}"):
        st.altair_chart(chart)


def show_insights(tasks: list[Task], everything: list[Task]) -> None:
    if everything:
        show_achievements(everything)
    if not tasks:
        st.info("Add some tasks to see charts.", icon=":material/insights:")
        return
    left, right = st.columns(2, gap="large")
    with left:
        order = ["Past", "Today", "Next 7 days", "Later", "No date"]
        groups = [(due_group(task), task.done) for task in tasks]
        show_breakdown("By due date", groups, order)
    with right:
        groups = [(task.priority or "None", task.done) for task in tasks]
        show_breakdown("By priority", groups, [*PRIORITIES, "None"])
    pairs = [(tag, task.done) for task in tasks for tag in task.tags or ("No tag",)]
    sizes = pd.Series([tag for tag, _ in pairs]).value_counts()
    top = [str(tag) for tag in sizes.index[:12]]
    show_breakdown("By tag", [pair for pair in pairs if pair[0] in top], top)


# ---------------------------------------------------------------------------
# FEATURE 14: exports, next to FEATURE 10: adding a whole list
# ---------------------------------------------------------------------------


def to_frame(tasks: list[Task]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id": task.id,
                "task": task.text,
                "status": DONE if task.done else TO_DO,
                "priority": task.priority or "",
                "due": task.due.isoformat() if task.due else "",
                "tags": ", ".join(task.tags),
            }
            for task in tasks
        ],
        columns=["id", "task", "status", "priority", "due", "tags"],
    )


def to_csv(tasks: list[Task]) -> bytes:
    frame = to_frame(tasks)
    # A cell that starts with one of these could run as a formula in Excel.
    frame["task"] = [f"'{t}" if t[:1] in "=+-@" else t for t in frame["task"]]
    return frame.to_csv(index=False).encode("utf-8-sig")


def to_calendar(tasks: list[Task]) -> str:
    """Open tasks with a due date as all-day events (iCalendar format)."""

    def fold(line: str) -> str:
        # The format allows 75 bytes per line. Longer lines continue after a space.
        pieces, piece = [], ""
        for letter in line:
            if len((piece + letter).encode()) > 73:
                pieces.append(piece)
                piece = ""
            piece += letter
        return "\r\n ".join([*pieces, piece])

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Task Manager//EN"]
    for task in tasks:
        if task.done or task.due is None:
            continue
        summary = re.sub(r"([\\;,])", r"\\\1", task.text)
        lines += [
            "BEGIN:VEVENT",
            f"UID:task-{task.id}@task-manager",
            f"DTSTAMP:{stamp}",
            f"DTSTART;VALUE=DATE:{task.due:%Y%m%d}",
            f"SUMMARY:{summary}",
            "END:VEVENT",
        ]
    lines.append("END:VCALENDAR")
    return "\r\n".join(fold(line) for line in lines) + "\r\n"


def show_bulk_and_export(tasks: list[Task], everything: list[Task]) -> None:
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Add a whole list")
        with st.form("bulk_add", clear_on_submit=True):
            st.text_area(
                "One task per line",
                key="bulk_text",
                height=180,
                placeholder="Read chapter 4 #school @friday\nEmail the teacher !high",
            )
            st.form_submit_button(
                "Add all", icon=":material/playlist_add:", on_click=queue_from_list
            )
    with right:
        st.subheader("Export")
        st.caption(
            f"The {count_of(len(tasks), 'task')} that match your filters. The calendar "
            "file holds open tasks that have a due date."
        )
        dated = sum(1 for task in tasks if task.due and not task.done)
        with st.container(horizontal=True):
            st.download_button(
                "CSV",
                to_csv(tasks),
                "tasks.csv",
                "text/csv",
                icon=":material/csv:",
                disabled=not tasks,
                on_click="ignore",
            )
            st.download_button(
                "JSON",
                to_frame(tasks).to_json(orient="records", indent=2, force_ascii=False),
                "tasks.json",
                "application/json",
                icon=":material/data_object:",
                disabled=not tasks,
                on_click="ignore",
            )
            st.download_button(
                f"Calendar ({dated})",
                to_calendar(tasks),
                "tasks.ics",
                "text/calendar",
                icon=":material/calendar_month:",
                disabled=not dated,
                on_click="ignore",
            )
        if everything:
            st.subheader("Preview")
            st.dataframe(to_frame(tasks), hide_index=True, height=220)


# ---------------------------------------------------------------------------
# FEATURE 15: API inspector
# ---------------------------------------------------------------------------

CONTRACT = (
    ("post", LOGIN_PATH),
    ("get", TASKS_PATH),
    ("post", TASKS_PATH),
    ("patch", f"{TASKS_PATH}/{{task_id}}"),
    ("get", STATS_PATH),
)


# What Python raises when JSON has a different shape than expected
NOT_AS_EXPECTED = (TypeError, AttributeError)


@st.cache_data(ttl="5m", show_spinner=False)
def fetch_api_paths(url: str) -> dict[str, list[str]]:
    """Read which endpoints the backend says it has (its OpenAPI document)."""
    response = requests.get(
        f"{url}/openapi.json", timeout=(CONNECT_TIMEOUT, READ_TIMEOUT)
    )
    response.raise_for_status()
    return {path: list(methods) for path, methods in response.json()["paths"].items()}


def describe_token(token: str) -> str:
    """Explain the token. A JWT carries readable data; other tokens are opaque.

    This only reads the token for display. Checking it is the backend's job.
    """
    parts = token.split(".")
    if len(parts) == 3:
        try:
            padded = parts[1] + "=" * (-len(parts[1]) % 4)
            claims = json.loads(base64.urlsafe_b64decode(padded))
            if "exp" in claims:
                expires = datetime.fromtimestamp(float(claims["exp"]))
                return f"JWT that expires at {expires:%H:%M on %d %b %Y}"
            return "JWT without an expiry time"
        except (ValueError, TypeError, OverflowError, OSError):
            pass
    return "Bearer token (random text that only the backend can look up)"


def show_inspector() -> None:
    log = list(st.session_state["log"])
    times = [entry["Milliseconds"] for entry in log if entry["Status"] != "No answer"]
    failed = sum(not entry["Status"].startswith("2") for entry in log)

    first, second, third, fourth = st.columns(4)
    first.metric("Requests logged", len(log), border=True)
    second.metric(
        "Typical time", f"{statistics.median(times or [0]):.0f} ms", border=True
    )
    slowest = max(times, default=0)
    third.metric("Slowest", f"{slowest:.0f} ms", border=True)
    fourth.metric("Not successful", failed, border=True)

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Request log")
        st.caption("The latest 100 requests. Passwords and tokens are never logged.")
        st.dataframe(pd.DataFrame(log), hide_index=True, height=330)
    with right:
        st.subheader("Contract check")
        st.caption("Does the backend have every endpoint that this app needs?")
        try:
            paths = fetch_api_paths(API_URL)
        except (requests.RequestException, ValueError, KeyError, *NOT_AS_EXPECTED):
            st.caption("The backend does not publish its API description.")
        else:
            rows = [
                {
                    "Endpoint": f"{method.upper()} {path}",
                    "Found": "Yes" if method in paths.get(path, []) else "Missing",
                }
                for method, path in CONTRACT
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.subheader("Your token")
        token = st.session_state["token"]
        st.text(f"{describe_token(token)}\nEnds in ...{token[-4:]}")


# ---------------------------------------------------------------------------
# FEATURE 12: live sync
# ---------------------------------------------------------------------------


def take_snapshot(tasks: list[Task]) -> dict[Any, bool]:
    return {task.id: task.done for task in tasks}


@st.fragment(run_every=SYNC_EVERY_SECONDS)
def live_sync() -> None:
    """Quietly compare the list with the API. Refresh the page if it changed."""
    before = st.session_state["snapshot"]
    # The page itself has just loaded the tasks? Then there is nothing to check yet.
    if time.monotonic() - st.session_state["loaded_at"] > SYNC_EVERY_SECONDS / 2:
        try:
            records = call("GET", TASKS_PATH)
            now = take_snapshot([to_task(item) for item in records])
        except ApiError:
            st.rerun()  # main() shows the login page or the offline page
        if now != before:
            added = len(now.keys() - before.keys())
            changed = sum(before[key] != now[key] for key in before.keys() & now.keys())
            tell("success", f"Updated elsewhere: {added} added, {changed} changed")
            st.rerun()
    st.caption(f"Last checked at {datetime.now():%H:%M:%S}")


def show_sidebar(elapsed_ms: float | None) -> None:
    """REQUIREMENT 1: who is logged in, and the logout button."""
    with st.sidebar:
        show_night_sky()
    with st.sidebar, st.container(key="side"):
        st.header(":material/task_alt: Task Manager")
        st.markdown(
            f":material/account_circle: Logged in as "
            f"**{plain(st.session_state['username'])}**"
        )
        st.button(
            "Log out", icon=":material/logout:", on_click=sign_out, width="stretch"
        )
        if elapsed_ms is None:
            st.markdown(":red-badge[:material/cloud_off: Backend offline]")
            return
        with st.container(key="online"):
            st.markdown(
                f":green-badge[:material/cloud_done: Online, {elapsed_ms:.0f} ms]"
            )
        st.session_state.setdefault("live", st.session_state.get("live_saved", True))
        live = st.toggle(
            "Live sync",
            key="live",
            help=f"Checks every {SYNC_EVERY_SECONDS} seconds for changes made in "
            "another window or by another program.",
        )
        st.session_state["live_saved"] = live
        st.session_state.setdefault(
            "animate", st.session_state.get("animate_saved", True)
        )
        st.session_state["animate_saved"] = st.toggle(
            "Animations", key="animate", help="Switch off for a page that stands still."
        )
        if live:
            live_sync()


FEATURE_GUIDE = [
    (
        "Resilient API client",
        "Everywhere",
        "Timeouts, reused connections, safe retries",
    ),
    ("Parallel loading", "Everywhere", "Tasks and statistics load at the same time"),
    (
        "Automatic reconnect",
        "Offline page",
        "Stop the backend, start it: page recovers",
    ),
    ("Outbox", ADD_TASK, "A task sent while offline is kept and delivered later"),
    ("Login protection", "Login page", "Five wrong passwords start a 30-second wait"),
    ("Smart entry", ADD_TASK, "Type: Finish essay #school !high @friday"),
    ("Duplicate detection", ADD_TASK, "Add nearly the same task twice to see it"),
    ("Saved filters", "Above the list", "Search and sort, then look at the address"),
    ("Board view", "Board", "Cards in To do and Done columns"),
    ("Bulk actions", "List, Bulk and export", "Add a whole list or complete all shown"),
    ("Undo", "List", "Steps back through up to 20 changes, bulk changes included"),
    ("Live sync", "Sidebar", "Open two windows and change a task in one of them"),
    ("Insights", "Insights", "Progress by due date, priority and tag"),
    ("Exports", "Bulk and export", "CSV, JSON, and a calendar file of due dates"),
    ("API inspector", "API", "Request log, response times, token, contract check"),
]


def show_feature_guide() -> None:
    st.subheader("The 15 extra features")
    guide = pd.DataFrame(FEATURE_GUIDE, columns=["Feature", "Where", "Try it"])
    guide.insert(0, "No.", range(1, len(guide) + 1))
    st.dataframe(guide, hide_index=True, height=35 * (len(guide) + 1) + 3)


def show_activity() -> None:
    st.subheader("Activity")
    activity = st.session_state["activity"]
    if activity:
        st.caption("What you did since you logged in, newest first.")
        st.dataframe(pd.DataFrame(activity), hide_index=True)
    else:
        st.caption("What you add, complete, reopen or undo appears here.")


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------


def guarded(step: Callable[[], Any]) -> Any:
    """REQUIREMENT 5: run a step that needs the API, and handle every failure.

    A 401 goes back to the login page. An unreachable backend shows the offline
    page. Both keep unsent tasks in the outbox.
    """
    try:
        return step()
    except Unauthorized:
        sign_out(SESSION_ENDED)
        st.rerun()
    except BackendDown:
        show_sidebar(None)
        show_offline()
    except ApiError as error:
        show_sidebar(None)
        st.title(PAGE_TITLE)
        st.error(plain(error), icon=ERROR_ICON)
        st.button("Try again", type="primary", icon=":material/refresh:")
    st.html(credit("page"))
    st.stop()


def main() -> None:
    start_session()
    st.set_page_config(
        page_title="Task Manager",
        page_icon=":material/task_alt:",
        layout="wide",
    )

    apply_style()
    show_sky(bold=st.session_state["token"] is None)

    # REQUIREMENT 1: the auth gate. Nothing below runs without a token.
    login_page = st.empty()
    if st.session_state["token"] is None:
        with login_page.container():
            show_login()
        return
    login_page.empty()  # Gone at once, not only when the whole page has loaded

    tasks, stats, elapsed_ms = guarded(load_data)
    guarded(lambda: send_outbox(tasks))
    st.session_state["snapshot"] = take_snapshot(tasks)
    st.session_state["loaded_at"] = time.monotonic()

    show_sidebar(elapsed_ms)
    celebrate(tasks)
    show_banner(tasks)
    with st.container():  # Always present, so messages never move the tabs
        show_messages()
    show_metrics(tasks, stats)
    show_add_form()
    shown = show_filters(tasks)

    names = (
        ":material/checklist: List",
        ":material/view_kanban: Board",
        ":material/trophy: Insights",
        ":material/ios_share: Bulk and export",
        ":material/history: Activity",
        ":material/lan: API",
        ":material/menu_book: Guide",
    )
    list_tab, board, insights, export, activity, api, guide = st.tabs(names)
    with list_tab:
        show_list(shown, tasks)
    with board:
        show_board(shown)
    with insights:
        show_insights(shown, tasks)
    with export:
        show_bulk_and_export(shown, tasks)
    with activity:
        show_activity()
    with api:
        show_inspector()
    with guide:
        show_feature_guide()
    st.html(credit("page"))


if __name__ == "__main__":
    main()
