"""코트 좌표: x는 골대를 바라볼 때 왼쪽이 음수, y는 엔드라인에서 거리(m). 앱의 좌표와 같다."""
import cv2, numpy as np
ARC=6.75; RIM=1.575
def lines():
    cy=RIM+np.sqrt(ARC**2-6.6**2); a=np.linspace(np.arcsin(-6.6/ARC),np.arcsin(6.6/ARC),40)
    b=np.linspace(-np.pi/2,np.pi/2,24)
    return [np.float32(l) for l in (np.c_[1.8*np.sin(b),5.8+1.8*np.cos(b)],np.c_[1.25*np.sin(b),RIM+1.25*np.cos(b)],[[-7.5,0],[7.5,0]],[[-2.45,0],[-2.45,5.8],[2.45,5.8],[2.45,0]],[[-6.6,0],[-6.6,cy]],[[6.6,0],[6.6,cy]],
        np.c_[ARC*np.sin(a),RIM+ARC*np.cos(a)],[[-7.5,0],[-7.5,14]],[[7.5,0],[7.5,14]],[[-7.5,14],[7.5,14]])]
def solve(points): # [(화면x,화면y),(코트x,코트y)]
    a=np.float32([p for p,_ in points]); b=np.float32([q for _,q in points]); return cv2.findHomography(b,a)[0]  # 코트 -> 화면
def overlay(im,H,color=(255,0,255)):
    out=im.copy(); h,w=im.shape[:2]
    for l in lines():
        d=np.concatenate([np.linspace(l[i],l[i+1],30) for i in range(len(l)-1)]); q=np.c_[d,np.ones(len(d))]@H.T; ok=q[:,2]>0.02*abs(H[2,2]) if H[2,2]>0 else q[:,2]<0
        p=q[:,:2]/q[:,2:]
        for i in range(len(p)-1):
            if ok[i] and ok[i+1] and np.abs(p[i:i+2]).max()<5000: cv2.line(out,tuple(int(v) for v in p[i]),tuple(int(v) for v in p[i+1]),color,2)
    return out
def white(im):
    g=im.min(axis=2); k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)); t=cv2.morphologyEx(g,cv2.MORPH_TOPHAT,k); m=(t>28).astype(np.uint8); m[int(im.shape[0]*.84):]=0; m[:int(im.shape[0]*.3)]=0; return m
def refine(im,H,radii=(24,16,10,7,5,5)):
    """투영한 코트 선 가까이의 흰 선을 찾아 변환을 다시 맞춘다. 맞은 점의 비율도 돌려준다."""
    m=white(im); h,w=m.shape; rate=0
    pts=np.concatenate([np.concatenate([np.linspace(l[i],l[i+1],max(2,int(np.hypot(*(l[i+1]-l[i]))/.12))) for i in range(len(l)-1)]) for l in lines()[:8]])
    tan=np.concatenate([np.concatenate([np.repeat((l[i+1]-l[i])[None]/np.hypot(*(l[i+1]-l[i])),max(2,int(np.hypot(*(l[i+1]-l[i]))/.12)),0) for i in range(len(l)-1)]) for l in lines()[:8]])
    pr=lambda q,H:(lambda z:z[:,:2]/z[:,2:])(np.c_[q,np.ones(len(q))]@H.T)
    for r in radii:
        a=pr(pts,H); b=pr(pts+tan*.05,H); d=b-a; n=np.c_[-d[:,1],d[:,0]]; n/=np.maximum(1e-6,np.hypot(*n.T))[:,None]
        vis=(a[:,0]>5)&(a[:,0]<w-5)&(a[:,1]>h*.3)&(a[:,1]<h*.84); A,B=[],[]
        for p,q,u in zip(a[vis],pts[vis],n[vis]):
            for s in sorted(range(-r,r+1),key=abs):
                x,y=p+u*s; x,y=int(round(x)),int(round(y))
                if 0<=x<w and 0<=y<h and m[y,x]:
                    A.append(p+u*s); B.append(q); break
        if len(A)<25: return H,0
        N,ok=cv2.findHomography(np.float32(B),np.float32(A),cv2.RANSAC,max(4,r*.5))
        if N is None: return H,0
        H=N; rate=int(ok.sum())/max(1,int(vis.sum()))
    return H,rate
def fit(I0,on):
    """선 위의 점들로 화면->코트 변환을 맞춘다. on: {'arc'|'base'|'side+'|'side-'|'ft'|'lane+'|'lane-'|'ftc'|'mid': [(화면x,화면y),...]}"""
    f={'arc':lambda x,y:np.hypot(x,y-RIM)-ARC,'base':lambda x,y:y,'side+':lambda x,y:x-7.5,'side-':lambda x,y:x+7.5,'ft':lambda x,y:y-5.8,'lane+':lambda x,y:x-2.45,'lane-':lambda x,y:x+2.45,'ftc':lambda x,y:np.hypot(x,y-5.8)-1.8,'mid':lambda x,y:y-14}
    S=np.diag([1/640,1/640,1]); p0=(I0@np.linalg.inv(S)); p=(p0/p0[2,2]).ravel()[:8]
    def res(p):
        M=np.append(p,1).reshape(3,3)@S; o=[]
        for k,v in on.items(): q=np.c_[np.float64(v),np.ones(len(v))]@M.T; o.append(f[k](q[:,0]/q[:,2],q[:,1]/q[:,2]))
        return np.concatenate(o)
    lam=1e-2; r=res(p)
    for _ in range(300):
        J=np.stack([(res(p+e)-r)/1e-6 for e in np.eye(8)*1e-6],1); d=np.linalg.solve(J.T@J+lam*np.diag(np.diag(J.T@J)+1e-9),-J.T@r); r2=res(p+d)
        if (r2**2).sum()<(r**2).sum(): p,r,lam=p+d,r2,lam/3
        else: lam*=4
        if lam>1e12: break
    return np.append(p,1).reshape(3,3)@S, r
