"""Task Manager API: the backend for the Module 6 Streamlit app.

A small FastAPI service that logs users in and keeps track of their tasks.
The frontend (my_frontend.py) talks to it over HTTP.

Endpoints:
    POST  /auth/token       Log in and receive an access token
    GET   /tasks            List the logged-in user's tasks
    POST  /tasks            Add a task
    PATCH /tasks/{task_id}  Switch a task between done and not done
    GET   /stats            Count the total, done and pending tasks

Every endpoint except /auth/token needs an "Authorization: Bearer <token>" header.

How to run:
    python Backend.py
    Then open http://127.0.0.1:8000/docs to try each endpoint in the browser.

This is a demo. Users, tokens and tasks are kept in memory, so restarting the
server logs everyone out and brings back the three starting tasks.
"""

import secrets
from typing import Annotated, Any

import uvicorn
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI()

# CORS decides which websites may call this API from a browser.
# Credentials (cookies) must stay off while every origin is allowed.
# This API does not use cookies: it reads the token from the Authorization header.
app.add_middleware(CORSMiddleware, allow_origins=["*"],
    allow_credentials=False, allow_methods=["*"], allow_headers=["*"])

# ---------------------------------------------------------------------------
# In-memory data (takes the place of a database)
# ---------------------------------------------------------------------------

# Simple in-memory auth (for demo only — not production!)
# A real app would store hashed passwords in a database, never plain text.
USERS = {"admin": "password123", "student": "learn2026"}
tokens: dict[str, str] = {}  # token -> username mapping

# Reads the token from the Authorization header, and answers 401 if there is none.
# tokenUrl tells the /docs page where to log in.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")

# In-memory tasks. The "user" field records who owns each one.
tasks: list[dict[str, Any]] = [
    {"id": 1, "title": "Complete Module 5", "done": True, "user": "admin"},
    {"id": 2, "title": "Start Module 6", "done": True, "user": "admin"},
    {"id": 3, "title": "Build Streamlit app", "done": False, "user": "admin"},
]
next_id = 4  # the id the next new task will get

# ---------------------------------------------------------------------------
# Request model
# ---------------------------------------------------------------------------


class TaskCreate(BaseModel):
    """The JSON body a client sends to add a task.

    FastAPI checks the body against this model and answers 422 if it does not fit.
    The server sets the id, status and owner, so the client only sends a title.
    """

    title: str


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------


def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]) -> str:
    """Find out which user a token belongs to.

    Args:
        token: The bearer token taken from the Authorization header.

    Returns:
        The username the token was given to at login.

    Raises:
        HTTPException: 401 if the token is unknown, for example after a restart.
    """
    username = tokens.get(token)
    if not username:
        raise HTTPException(status_code=401, detail="Invalid token")
    return username


# Any endpoint with a "user: CurrentUser" parameter requires a valid token
CurrentUser = Annotated[str, Depends(get_current_user)]


@app.post("/auth/token", responses={401: {"description": "Invalid credentials"}})
def login(form_data: Annotated[OAuth2PasswordRequestForm, Depends()]) -> dict[str, str]:
    """Log a user in and give them an access token.

    Args:
        form_data: The username and password, sent as form fields (not JSON).

    Returns:
        The access token and its type, "bearer".

    Raises:
        HTTPException: 401 if the username or password is wrong.
    """
    # An unknown username gives None, which never matches a password. Both mistakes
    # get the same answer, so nobody can use it to find out which usernames exist.
    if USERS.get(form_data.username) != form_data.password:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    # 32 random bytes, written as 64 characters: far too many to guess
    token = secrets.token_hex(32)
    tokens[token] = form_data.username
    return {"access_token": token, "token_type": "bearer"}


# ---------------------------------------------------------------------------
# Task endpoints
# ---------------------------------------------------------------------------


@app.get("/tasks")
def get_tasks(user: CurrentUser) -> list[dict[str, Any]]:
    """List every task that belongs to the logged-in user.

    Args:
        user: The logged-in username, found from the token.

    Returns:
        The user's tasks, oldest first. The list is empty if they have none.
    """
    return [t for t in tasks if t["user"] == user]


@app.post("/tasks", status_code=201)
def create_task(task: TaskCreate, user: CurrentUser) -> dict[str, Any]:
    """Add a new task for the logged-in user.

    Args:
        task: The request body, which holds the title.
        user: The logged-in username, found from the token.

    Returns:
        The new task, including the id the server gave it.
    """
    global next_id
    # Every task starts as not done and belongs to whoever created it
    new_task = {"id": next_id, "title": task.title, "done": False, "user": user}
    tasks.append(new_task)
    next_id += 1
    return new_task


@app.patch("/tasks/{task_id}", responses={404: {"description": "Task not found"}})
def toggle_task(task_id: int, user: CurrentUser) -> dict[str, Any]:
    """Switch a task between done and not done.

    Args:
        task_id: The id of the task, taken from the web address.
        user: The logged-in username, found from the token.

    Returns:
        The task with its new status.

    Raises:
        HTTPException: 404 if the user has no task with this id.
    """
    for task in tasks:
        # Checking the owner as well stops users from changing each other's tasks
        if task["id"] == task_id and task["user"] == user:
            task["done"] = not task["done"]
            return task
    # Someone else's task also gets this answer, so it does not reveal that it exists
    raise HTTPException(status_code=404, detail="Task not found")


@app.get("/stats")
def get_stats(user: CurrentUser) -> dict[str, int]:
    """Count the logged-in user's tasks.

    Args:
        user: The logged-in username, found from the token.

    Returns:
        The number of tasks in total, done and pending (not done yet).
    """
    user_tasks = [t for t in tasks if t["user"] == user]
    total = len(user_tasks)
    done = sum(1 for t in user_tasks if t["done"])
    return {"total": total, "done": done, "pending": total - done}


# ---------------------------------------------------------------------------
# Start the server
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Lets you start the API with the Run button or "python Backend.py"
    # This event loop avoids a Python bug on Windows, where one broken connection
    # can stop the server from answering
    uvicorn.run(app, host="127.0.0.1", port=8000, loop="asyncio:SelectorEventLoop")
