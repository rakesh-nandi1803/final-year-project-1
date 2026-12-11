
import streamlit as st
import pandas as pd
import joblib, sqlite3, hashlib, hmac, secrets, json
from pathlib import Path
from datetime import datetime

HERE = Path(__file__).parent
MODEL_FILE = HERE / "fraud_detection_model.joblib"
DB_FILE = HERE / "fraud_users.db"
import train_model
from train_model import CATEGORIES, CHANNELS, FEATURES, build_row

st.set_page_config(page_title="Sentinel | Fraud Intelligence", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
.stApp{background:radial-gradient(circle at 10% 0%,#183052 0,#09111f 42%,#080d17 100%);color:#edf4ff}
.block-container{max-width:1180px;padding-top:2rem}
header[data-testid="stHeader"]{background:transparent}
footer,#MainMenu{visibility:hidden}
.brand{font:800 1.3rem Manrope;color:#f4f8ff;letter-spacing:2px}
.brand span,.cyan{color:#45d6d0}
.hero{font:800 clamp(2.3rem,5vw,4rem) Manrope;line-height:1.1;color:#f4f8ff;margin:.7rem 0}
.copy,.muted{color:#9eb0c9;line-height:1.7}
.panel,.stat{background:linear-gradient(145deg,#14243a,#101a2b);border:1px solid #2a405e;border-radius:18px;padding:1.3rem}
.eyebrow{color:#45d6d0;font-size:.75rem;font-weight:700;letter-spacing:2px}
.stTextInput input,.stNumberInput input{background:#0b1525!important;color:#f4f8ff!important;border:1px solid #304765!important;border-radius:10px!important}
.stTextInput label,.stNumberInput label{color:#c6d5e8!important}
.stButton>button,.stFormSubmitButton>button{background:linear-gradient(100deg,#45d6d0,#7192ff);color:#07111f;border:0;border-radius:10px;font-weight:800;min-height:2.8rem}
div[data-testid="stForm"]{background:#101a2b;border:1px solid #2a405e;border-radius:16px;padding:1rem}
div[data-testid="stTabs"] button{color:#c4d2e6}
hr{border-color:#2a405e}
</style>
""", unsafe_allow_html=True)

def connect():
    c=sqlite3.connect(DB_FILE)
    c.execute("""CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY,name TEXT,email TEXT UNIQUE,salt BLOB,pwhash BLOB)""")
    c.execute("""CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY,user_id INTEGER,prob REAL,decision TEXT,threshold REAL,created TEXT)""")
    if "details" not in [r[1] for r in c.execute("PRAGMA table_info(history)")]:
        c.execute("ALTER TABLE history ADD COLUMN details TEXT")
    c.commit()
    return c

def pw_hash(password,salt=None):
    salt=salt or secrets.token_bytes(16)
    return salt,hashlib.pbkdf2_hmac("sha256",password.encode(),salt,250000)

def signup(name,email,password):
    salt,digest=pw_hash(password)
    c=connect()
    try:
        c.execute("INSERT INTO users(name,email,salt,pwhash) VALUES(?,?,?,?)",(name.strip(),email.strip().lower(),salt,digest))
        c.commit()
        return True,"Account created. Please sign in."
    except sqlite3.IntegrityError:
        return False,"This email is already registered."
    finally:c.close()

def login(email,password):
    c=connect()
    row=c.execute("SELECT id,name,salt,pwhash FROM users WHERE email=?",(email.strip().lower(),)).fetchone()
    c.close()
    if not row:return None
    _,digest=pw_hash(password,row[2])
    return {"id":row[0],"name":row[1],"email":email.strip().lower()} if hmac.compare_digest(digest,row[3]) else None

def save_result(uid,p,d,t,details=None):
    c=connect()
    c.execute("INSERT INTO history(user_id,prob,decision,threshold,created,details) VALUES(?,?,?,?,?,?)",
              (uid,p,d,t,datetime.now().strftime("%Y-%m-%d %H:%M:%S"),json.dumps(details or {})))
    c.commit();c.close()

def get_history(uid):
    c=connect()
    df=pd.read_sql_query("SELECT created AS Analyzed_On,details,decision AS Decision,prob AS Fraud_Probability,threshold AS Threshold FROM history WHERE user_id=? ORDER BY id DESC LIMIT 100",c,params=(uid,))
    c.close()
    if not df.empty:
        d=df.pop("details").apply(lambda x: json.loads(x) if x else {})
        df.insert(1,"Transaction_Date",d.apply(lambda x:x.get("date","—")))
        df.insert(2,"Amount",d.apply(lambda x:f"{x['amount']:,.2f}" if "amount" in x else "—"))
        df.insert(3,"Category",d.apply(lambda x:x.get("category","—")))
        df["Fraud_Probability"]=(df.Fraud_Probability*100).round(2).astype(str)+"%"
        df["Threshold"]=(df.Threshold*100).round(1).astype(str)+"%"
    return df

connect().close()
if "user" not in st.session_state: st.session_state.user=None
if "last" not in st.session_state: st.session_state.last=None

def brand():
    st.markdown('<div class="brand">◈ SENTINEL<span>.</span></div>',unsafe_allow_html=True)

def auth_page():
    brand()
    left,right=st.columns([1.15,.85],gap="large")
    with left:
        st.markdown('<div class="eyebrow">MACHINE LEARNING · TRANSACTION SECURITY</div>',unsafe_allow_html=True)
        st.markdown('<div class="hero">Smarter fraud detection.<br><span class="cyan">Clearer decisions.</span></div>',unsafe_allow_html=True)
        st.markdown('<div class="copy">A modern workspace to test transaction patterns, review risk predictions and track your analysis history.</div>',unsafe_allow_html=True)
        st.write("")
        st.markdown('<div class="panel"><div class="eyebrow">YOUR WORKSPACE</div><h3>Everything in one place</h3><p class="muted">✦ Instant model predictions<br>✦ Fraud probability and risk threshold<br>✦ Personal analysis history<br>✦ Downloadable reports</p></div>',unsafe_allow_html=True)
        st.caption("Academic demonstration interface")
    with right:
        st.markdown('<div class="panel">',unsafe_allow_html=True)
        st.markdown("### Welcome to Sentinel")
        st.markdown('<p class="muted">Sign in or create an account to continue.</p>',unsafe_allow_html=True)
        tab1,tab2=st.tabs(["Sign in","Create account"])
        with tab1:
            with st.form("login"):
                e=st.text_input("Email address",placeholder="you@example.com")
                p=st.text_input("Password",type="password")
                go=st.form_submit_button("Sign in →",use_container_width=True)
            if go:
                u=login(e,p)
                if u: st.session_state.user=u;st.rerun()
                else: st.error("Email or password is incorrect.")
        with tab2:
            with st.form("signup"):
                n=st.text_input("Full name")
                e=st.text_input("Email address",key="signup_email")
                p=st.text_input("Create password",type="password",key="signup_pw")
                cp=st.text_input("Confirm password",type="password")
                go=st.form_submit_button("Create account →",use_container_width=True)
            if go:
                if not n.strip() or not e.strip() or not p: st.error("Please complete all fields.")
                elif "@" not in e or "." not in e.split("@")[-1]: st.error("Enter a valid email.")
                elif len(p)<8: st.error("Use a password with at least 8 characters.")
                elif p!=cp: st.error("Passwords do not match.")
                else:
                    ok,msg=signup(n,e,p)
                    (st.success if ok else st.error)(msg)
        st.markdown('</div>',unsafe_allow_html=True)

if st.session_state.user is None:
    auth_page()
    st.stop()

user=st.session_state.user
brand()
with st.sidebar:
    brand()
    st.write(" ")
    st.markdown(f"**{user['name']}**")
    st.caption(user["email"])
    page=st.radio("WORKSPACE",["Overview","New analysis","History"],key="page")
    st.divider()
    if st.button("Log out",use_container_width=True):
        st.session_state.user=None
        st.session_state.last=None
        st.rerun()

st.markdown(f'<p class="muted">Good to see you, {user["name"].split()[0]}.</p>',unsafe_allow_html=True)
@st.cache_resource(show_spinner="Preparing model…")
def load_model():
    try:
        m=joblib.load(MODEL_FILE)
        if list(getattr(m,"feature_names_in_",[]))==FEATURES: return m
    except Exception: pass
    return train_model.train()   # old/incompatible model file -> retrain automatically
model=load_model()

if page=="Overview":
    st.markdown('<div class="hero" style="font-size:2.8rem">Fraud intelligence <span class="cyan">overview.</span></div>',unsafe_allow_html=True)
    st.markdown('<p class="copy">Your personal workspace for transaction risk analysis.</p>',unsafe_allow_html=True)
    hist=get_history(user["id"])
    total=len(hist)
    fraud=int((hist.Decision=="Potential Fraud").sum()) if total else 0
    legit=total-fraud
    a,b,c=st.columns(3)
    for col,label,val in [(a,"ANALYSES RUN",total),(b,"POTENTIAL FRAUD",fraud),(c,"LIKELY LEGITIMATE",legit)]:
        with col: st.markdown(f'<div class="stat"><div class="muted">{label}</div><div class="hero" style="font-size:2rem;margin:.3rem 0">{val}</div></div>',unsafe_allow_html=True)
    st.write("")
    x,y=st.columns([1.2,.8])
    with x:
        st.markdown('<div class="panel"><div class="eyebrow">GET STARTED</div><h3>Analyze a transaction</h3><p class="muted">Enter the transaction details and receive a risk score with a clear result.</p></div>',unsafe_allow_html=True)
        st.button("Start new analysis →",use_container_width=True,on_click=lambda:st.session_state.update(page="New analysis"))
    with y:
        st.markdown('<div class="panel"><div class="eyebrow">MODEL STATUS</div><h3 class="cyan">● Model loaded</h3><p class="muted">Date, amount, category, channel &amp; 7 more inputs<br>Trained ML pipeline</p></div>',unsafe_allow_html=True)
    st.info("Demo limitation: the model is trained on synthetic (generated) transactions. It is not trained on real bank data and must not be used for real decisions.")
elif page=="New analysis":
    st.markdown("## New transaction analysis")
    st.markdown('<p class="muted">Enter the transaction details below.</p>',unsafe_allow_html=True)
    with st.form("analysis"):
        c1,c2,c3=st.columns(3)
        txn_date=c1.date_input("Transaction date",value=datetime.now().date())
        txn_time=c2.time_input("Transaction time",value=datetime.now().time().replace(second=0,microsecond=0))
        amount=c3.number_input("Amount",min_value=0.0,value=500.0,step=10.0,format="%.2f")
        c1,c2,c3=st.columns(3)
        category=c1.selectbox("Merchant category",CATEGORIES)
        channel=c2.selectbox("Payment channel",CHANNELS)
        distance=c3.number_input("Distance from home (km)",min_value=0.0,value=5.0,step=1.0)
        c1,c2,c3=st.columns(3)
        txns24=c1.number_input("Transactions in last 24 hours",min_value=0,value=1,step=1)
        avg30=c2.number_input("Average transaction, last 30 days",min_value=1.0,value=500.0,step=10.0,format="%.2f")
        age=c3.number_input("Account age (days)",min_value=0,value=730,step=30)
        c1,c2=st.columns(2)
        intl=c1.checkbox("International transaction")
        newdev=c2.checkbox("New / unrecognised device")
        threshold=st.slider("Fraud decision threshold",0.01,0.99,0.50,0.01)
        submitted=st.form_submit_button("Analyze transaction",use_container_width=True)
    if submitted:
        try:
            row=build_row(txn_date,txn_time,amount,category,channel,distance,txns24,avg30,age,intl,newdev)
            prob=float(model.predict_proba(row)[0][1])
            decision="Potential Fraud" if prob>=threshold else "Likely Legitimate"
            save_result(user["id"],prob,decision,threshold,
                        {"date":f"{txn_date} {txn_time.strftime('%H:%M')}","amount":float(amount),"category":category,"channel":channel})
            st.session_state.last={"prob":prob,"decision":decision,"threshold":threshold}
            st.rerun()
        except Exception as ex:st.error(f"Prediction failed: {ex}")
    if st.session_state.last:
        r=st.session_state.last
        st.divider()
        st.markdown("### Analysis result")
        a,b,c=st.columns(3)
        a.metric("Fraud probability",f"{r['prob']*100:.2f}%")
        b.metric("Decision",r["decision"])
        c.metric("Threshold",f"{r['threshold']*100:.0f}%")
        st.progress(r["prob"])
        (st.error if r["decision"]=="Potential Fraud" else st.success)(
            "Potential fraud pattern flagged. Review this result." if r["decision"]=="Potential Fraud" else "The model classifies this input as likely legitimate."
        )
        st.caption("Demo prediction only. Do not use for real financial approvals or rejections.")
else:
    st.markdown("## Analysis history")
    st.markdown('<p class="muted">Your recent predictions saved on this computer.</p>',unsafe_allow_html=True)
    hist=get_history(user["id"])
    if hist.empty: st.info("No analyses yet. Run your first analysis.")
    else:
        st.dataframe(hist,use_container_width=True,hide_index=True)
        st.download_button("Download history CSV",hist.to_csv(index=False).encode(), "fraud_history.csv","text/csv")
