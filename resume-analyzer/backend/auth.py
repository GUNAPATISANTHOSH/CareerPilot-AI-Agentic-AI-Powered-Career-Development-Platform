import os, secrets, hashlib
from datetime import datetime, timedelta, timezone
from contextvars import ContextVar
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, EmailStr, Field
from pwdlib import PasswordHash
import jwt
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from database import SessionLocal
import models

router = APIRouter(prefix='/auth')
uid = ContextVar('user_id', default=None)
hasher = PasswordHash.recommended()
DUMMY = hasher.hash('not-a-real-password')
def secret():
    value = os.environ.get('AUTH_SECRET','')
    if len(value) < 32: raise RuntimeError('Set AUTH_SECRET to a random secret of at least 32 characters')
    return value

def now(): return datetime.now(timezone.utc).replace(tzinfo=None)
def digest(s): return hashlib.sha256(s.encode()).hexdigest()
def profile(u): return {'id':u.id,'name':u.name,'email':u.email}
def issue(db,u):
    refresh=secrets.token_urlsafe(48)
    s=models.AuthSession(user_id=u.id,refresh_hash=digest(refresh),expires_at=now()+timedelta(days=7))
    db.add(s); db.flush()
    token=jwt.encode({'sub':str(u.id),'sid':s.id,'exp':datetime.now(timezone.utc)+timedelta(minutes=15),'aud':'careerpilot'},secret(),algorithm='HS256')
    db.commit()
    return {'access_token':token,'refresh_token':refresh,'token_type':'bearer','user':profile(u)}

class Login(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1,max_length=128)
class Register(Login):
    name: str = Field(min_length=1,max_length=100)
    password: str = Field(min_length=12,max_length=128)
class Refresh(BaseModel):
    refresh_token: str = Field(max_length=256)
class Profile(BaseModel):
    name: str = Field(min_length=1,max_length=100)
class Password(BaseModel):
    current_password: str = Field(max_length=128)
    new_password: str = Field(min_length=12,max_length=128)

@router.post('/register',status_code=201)
def register(data:Register):
    with SessionLocal() as db:
        u=models.User(name=data.name.strip(),email=data.email.lower(),hashed_password=hasher.hash(data.password))
        if not u.name: raise HTTPException(422,'Name required')
        db.add(u)
        try: db.commit()
        except IntegrityError: db.rollback(); raise HTTPException(409,'Account already exists')
        return profile(u)
@router.post('/login')
def login(data:Login):
    with SessionLocal() as db:
        u=db.scalar(select(models.User).where(models.User.email==data.email.lower()))
        valid=hasher.verify(data.password,u.hashed_password if u else DUMMY)
        if not u or not valid: raise HTTPException(401,'Invalid credentials')
        return issue(db,u)
@router.post('/refresh')
def refresh(data:Refresh):
    with SessionLocal() as db:
        s=db.scalar(select(models.AuthSession).where(models.AuthSession.refresh_hash==digest(data.refresh_token)).with_for_update())
        if not s or s.expires_at<=now(): raise HTTPException(401,'Session expired')
        u=db.get(models.User,s.user_id); db.delete(s)
        return issue(db,u)
@router.get('/me')
def me():
    with SessionLocal() as db: return profile(db.get(models.User,uid.get()))
@router.patch('/profile')
def update(data:Profile):
    with SessionLocal() as db:
        u=db.get(models.User,uid.get()); u.name=data.name.strip()
        if not u.name: raise HTTPException(422,'Name required')
        db.commit(); return profile(u)
@router.post('/change-password')
def change(data:Password):
    with SessionLocal() as db:
        u=db.get(models.User,uid.get())
        if not hasher.verify(data.current_password,u.hashed_password): raise HTTPException(400,'Incorrect password')
        u.hashed_password=hasher.hash(data.new_password)
        for s in db.scalars(select(models.AuthSession).where(models.AuthSession.user_id==u.id)): db.delete(s)
        db.commit(); return {'message':'Password changed; sign in again'}
@router.post('/logout')
def logout(request:Request):
    with SessionLocal() as db:
        s=db.get(models.AuthSession,request.state.sid)
        if s: db.delete(s); db.commit()
    return {'message':'Signed out'}

async def authenticate(request,call_next):
    public={('GET','/'),('GET','/health'),('GET','/docs'),('GET','/openapi.json'),('GET','/redoc'),('GET','/docs/oauth2-redirect'),('POST','/auth/login'),('POST','/auth/register'),('POST','/auth/refresh')}
    if (request.method,request.url.path) in public: return await call_next(request)
    try:
        scheme,token=request.headers.get('Authorization','').split(' ',1)
        if scheme.lower()!='bearer': raise ValueError()
        claims=jwt.decode(token,secret(),algorithms=['HS256'],audience='careerpilot',options={'require':['exp','sub','sid']})
        user=int(claims['sub']); sid=int(claims['sid'])
        from starlette.concurrency import run_in_threadpool
        def valid():
            with SessionLocal() as db:
                s=db.get(models.AuthSession,sid)
                return s is not None and s.user_id==user and s.expires_at>now()
        if not await run_in_threadpool(valid): raise ValueError()
    except (ValueError,TypeError,KeyError,jwt.InvalidTokenError): return JSONResponse({'detail':'Sign in required'},401)
    request.state.sid=sid
    marker=uid.set(user)
    try: return await call_next(request)
    finally: uid.reset(marker)

def owned(db,model,key):
    row=db.get(model,key)
    if row is None: return None
    if hasattr(row,'user_id'): return row if row.user_id==uid.get() and uid.get() is not None else None
    return row if owned(db,models.LearningRoadmap,row.roadmap_id) else None

@router.get('/roadmaps')
def roadmaps():
    with SessionLocal() as db:
        return [{'roadmap_id':r.id,'goal':r.goal} for r in db.scalars(select(models.LearningRoadmap).where(models.LearningRoadmap.user_id==uid.get()).order_by(models.LearningRoadmap.id.desc()))]
