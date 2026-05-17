import os

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer

_oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/token")
_ALGORITHM = "HS256"


def _secret() -> str:
    secret = os.getenv("JWT_SECRET", "")
    if not secret:
        raise RuntimeError("JWT_SECRET не задан")
    return secret


def get_current_user(token: str = Depends(_oauth2_scheme)) -> str:
    try:
        payload = jwt.decode(token, _secret(), algorithms=[_ALGORITHM])
        if payload.get("type") != "access":
            raise ValueError("wrong token type")
        username: str = payload["sub"]
    except (jwt.PyJWTError, KeyError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="невалидный токен",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return username
