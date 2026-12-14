"""Minimal accounts and isolated historical profile bindings."""

import sqlite3

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(min_length=3, max_length=32, pattern=r"^[a-zA-Z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=128)

    @field_validator("username", mode="before")
    @classmethod
    def normalize(cls, value):
        return value.strip().casefold() if isinstance(value, str) else value


class DemoProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ml_user_id: int | None = Field(default=None, gt=0, strict=True)


def auth_routes(store) -> APIRouter:
    router = APIRouter(prefix="/api")

    def current(request):
        account = store.account(request.cookies.get("mrl_session"))
        if account is None:
            raise HTTPException(401, "Login required")
        return account

    @router.post("/auth/register", status_code=201)
    def register(body: Credentials):
        try:
            uid = store.register(body.username, body.password)
        except sqlite3.IntegrityError:
            raise HTTPException(409, "Username already registered") from None
        return {"account_id": uid, "username": body.username}

    @router.post("/auth/login")
    def login(body: Credentials, response: Response):
        token = store.login(body.username, body.password)
        if token is None:
            raise HTTPException(401, "Invalid username or password")
        # Local HTTP development only. Use secure=True when deploying with HTTPS.
        response.set_cookie("mrl_session", token, httponly=True, samesite="lax", max_age=86400)
        return {"status": "signed_in"}

    @router.post("/auth/logout")
    def logout(request: Request, response: Response):
        store.logout(request.cookies.get("mrl_session", ""))
        response.delete_cookie("mrl_session")
        return {"status": "signed_out"}

    @router.get("/me")
    def me(request: Request):
        return {**current(request), "dataset_id": store.metadata()["identity"]["dataset_id"],
                "as_of": store.metadata()["as_of"]}

    @router.put("/me/demo-profile")
    def bind(body: DemoProfile, request: Request):
        account = current(request)
        if account['role'] != 'admin':
            raise HTTPException(403, 'Administrator required')
        try:
            store.bind(account["id"], body.ml_user_id)
        except ValueError:
            raise HTTPException(404, "Historical user not found") from None
        return me(request)

    return router
