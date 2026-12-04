import pickle, json, numpy as np, cv2, struct, glob
from PIL import Image, ImageDraw, ImageFont
W='/mnt/user-data/uploads/Documents/OralScan/work'; SH=W+'/iop/shadow/IOP-Compass'
res=pickle.load(open('occl.pkl','rb'))
SWQ={1:2,2:1,3:4,4:3}; cor=lambda f: SWQ[f//10]*10+f%10
BLU=np.array([180,119,31],float); ORG=np.array([30,110,230],float)  # BGR
BLUr=(31,119,180); ORGr=(230,110,30)
def fnt(b,s): return ImageFont.truetype(glob.glob('/usr/share/fonts/truetype/liberation*/LiberationSans-%s.ttf'%('Bold' if b else 'Regular'))[0],s)
PC=json.load(open(W+'/study/v13/side_photo_calib.json')); X=json.load(open(W+'/study/v13/side_xai.json'))
def pphoto(z):
    v=float(np.interp(abs(z),PC['abs_z'],PC['p_correct'])); return '>99%' if v>=0.995 else f'{round(100*v)}%'
def label(im,items,F,gap=6):
    # items: (txt, cx, top, bot, upper). Upper teeth labelled above, lower teeth below, with a short leader line.
    d=ImageDraw.Draw(im); hh=F.size*0.65+3; placed=[]
    for txt,cx,top,bot,up in sorted(items,key=lambda t:t[1]):
        tw=F.getlength(txt)/2+4; k=0
        while True:
            cy=(top-gap-hh-k*(2*hh+2)) if up else (bot+gap+hh+k*(2*hh+2))
            box=(cx-tw,cy-hh,cx+tw,cy+hh)
            if all(box[2]<=q[0]+1 or box[0]>=q[2]-1 or box[3]<=q[1]+1 or box[1]>=q[3]-1 for q in placed) or k>4: break
            k+=1
        placed.append(box)
        d.line([cx,(box[3] if up else box[1]),cx,(top+3 if up else bot-3)],fill=(40,40,40),width=1)
        d.rectangle(box,fill=(40,40,40)); d.text((cx-tw+4,cy-F.size*0.6),txt,font=F,fill=(255,255,255))
GEM={'Center':(768,220),'Right':(379,297)}   # tooth jewel on 22 (patient 115), original image pixels
def jewel(im,gx,gy,lx,ly,F):
    # label in the gingiva with a thin arrow that stops just short of the jewel
    d=ImageDraw.Draw(im); col=(255,215,0)
    txt='Tooth jewel'; tw=F.getlength(txt); bx=(lx-tw/2-6,ly-F.size*0.7,lx+tw/2+6,ly+F.size*0.7)
    vx,vy=gx-lx,gy-ly; n=(vx*vx+vy*vy)**0.5; ux,uy=vx/n,vy/n; ex,ey=gx-ux*10,gy-uy*10
    sx,sy=lx+ux*(F.size*0.7/abs(uy) if abs(uy)>0.3 else tw/2+6),ly+uy*(F.size*0.7/abs(uy) if abs(uy)>0.3 else 0)
    d.line([sx,sy,ex,ey],fill=col,width=2)
    px,py=-uy,ux; d.polygon([(ex,ey),(ex-ux*9+px*4,ey-uy*9+py*4),(ex-ux*9-px*4,ey-uy*9-py*4)],fill=col)
    d.rectangle(bx,fill=(40,40,40),outline=col,width=2); d.text((lx-tw/2,ly-F.size*0.62),txt,font=F,fill=(255,255,255))
def badge(im,txt,x,y,col,F):
    d=ImageDraw.Draw(im); tw=F.getlength(txt); d.rectangle([x,y,x+tw+16,y+F.size+12],fill=col); d.text((x+8,y+5),txt,font=F,fill='white')
def all_lat(p,v):
    img=res[(p,v)]['img']; Wd,H=struct.unpack('>II',open(f'{SH}/Patient_{p}/IOP_{v}_{p}.png','rb').read(24)[16:24]); s_=img.shape[1]/Wd
    out={}
    for t in json.load(open(f'{SH}/Patient_{p}/IOP_{v}_{p}.json'))['teeth']:
        f=int(t['FDI_NUM'])
        if f%10>5: continue
        out[f]=[np.round(np.array(c,float).reshape(-1,2)*s_).astype(np.int32) for c in t['contours']]
    return out
def ext(pts):
    P_=np.concatenate(pts); return (P_[:,0].mean(),P_[:,1].min(),P_[:,1].max())
def lateral(p,v):
    R=res[(p,v)]; img=R['img'].astype(float); Hh,Ww=img.shape[:2]
    G=np.zeros((Hh,Ww)); M=np.zeros((Hh,Ww),bool); cent={}
    for f,t in R['teeth'].items():
        y0,x0,h,w,S,oy,ox=t['box']
        Hs=cv2.resize(t['H'],(S,S),interpolation=cv2.INTER_CUBIC)[oy:oy+h,ox:ox+w]
        ms=cv2.resize(t['m'],(S,S),interpolation=cv2.INTER_NEAREST)[oy:oy+h,ox:ox+w]>0
        sgn=1 if f//10 in (1,4) else -1   # >0 => region matches the frontal tooth on the patient's right
        G[y0:y0+h,x0:x0+w][ms]=sgn*Hs[ms]; M[y0:y0+h,x0:x0+w]|=ms
        ys,xs=np.nonzero(ms); cent[f]=(x0+xs.mean(),y0+ys.min(),y0+ys.max())
    sc=np.percentile(np.abs(G[M]),98); a=(np.clip(np.abs(G)/sc,0,1)*0.7)[...,None]
    col=np.where((G>0)[...,None],BLU,ORG); out=np.where(M[...,None],(1-a)*img+a*col,img).astype(np.uint8)
    for f,t in R['teeth'].items():
        y0,x0,h,w,S,oy,ox=t['box']; ms=(cv2.resize(t['m'],(S,S),interpolation=cv2.INTER_NEAREST)[oy:oy+h,ox:ox+w]>0).astype(np.uint8)
        cs,_=cv2.findContours(ms,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(out[y0:y0+h,x0:x0+w],cs,-1,(255,255,255),1,cv2.LINE_AA)
    AL=all_lat(p,v)
    for f,pts in AL.items():
        if f not in R['teeth']: cv2.polylines(out,pts,True,(170,170,170),1,cv2.LINE_AA)
    im=Image.fromarray(out[:,:,::-1]); return im,{cor(f):ext(pts) for f,pts in AL.items()}
def shade(p,v):
    R=res[(p,v)]; img=R['img'].astype(float); out=img.copy()
    vals={f:float(t['col'].sum())*(1 if f//10 in (1,4) else -1) for f,t in R['teeth'].items()}
    mx=max(abs(x) for x in vals.values())
    AL=all_lat(p,v)
    for f,pts in AL.items():
        if f not in vals: continue
        m=np.zeros(img.shape[:2],np.uint8); cv2.fillPoly(m,pts,1); m=m>0
        a=0.75*min(1,abs(vals[f])/mx); c=BLU if vals[f]>0 else ORG
        out[m]=(1-a)*img[m]+a*c
    out=out.astype(np.uint8)
    for f,pts in AL.items(): cv2.polylines(out,pts,True,(255,255,255) if f in vals else (170,170,170),1,cv2.LINE_AA)
    return Image.fromarray(out[:,:,::-1])
def frontal(p,keys):
    img=cv2.imread(f'{W}/iop/out/full/IOP-Compass__Patient_{p}__IOP_Center_{p}.jpg')
    Wd,H=struct.unpack('>II',open(f'{SH}/Patient_{p}/IOP_Center_{p}.png','rb').read(24)[16:24]); s=img.shape[1]/Wd
    T=json.load(open(f'{SH}/Patient_{p}/IOP_Center_{p}.json'))['teeth']; ov=img.copy(); cent={}
    for t in T:
        f=int(t['FDI_NUM'])
        if f%10>5: continue
        col=tuple(int(x) for x in (BLU if f//10 in (1,4) else ORG))
        for c in t['contours']:
            pts=np.round(np.array(c,float).reshape(-1,2)*s).astype(np.int32); cv2.fillPoly(ov,[pts],col); cv2.polylines(img,[pts],True,col,3,cv2.LINE_AA)
        P_=np.concatenate([np.array(c,float).reshape(-1,2)*s for c in t['contours']]); cent[f]=(P_[:,0].mean(),P_[:,1].min(),P_[:,1].max())
    return Image.fromarray(img[:,:,::-1]),cent
def bars(p,v,Wd,Ht,side):
    R=res[(p,v)]['teeth']; Q=(1,4) if side=='right' else (2,3)
    fs=sorted([f for f in R if cor(f)//10 in Q],key=lambda f:(cor(f)//10 in (3,4),cor(f)%10))
    rows=[]
    for f in fs:
        t=R[f]; sgn=1 if f//10 in (1,4) else -1
        rows.append((cor(f),t['dino']*sgn,float(t['col'].sum())*sgn))
    names=['Anatomy','Shade']
    im=Image.new('RGB',(Wd,Ht),'white'); d=ImageDraw.Draw(im)
    F=fnt(0,15); FB=fnt(1,15); lw=150; top=34; rh=(Ht-top-30)/2; n=len(rows); cw=(Wd-lw-14)/n
    mx=max(abs(x) for r in rows for x in r[1:]) or 1
    for i,r in enumerate(rows):
        s_=str(r[0]); d.text((lw+i*cw+cw/2-FB.getlength(s_)/2,8),s_,font=FB,fill=(40,40,40))
    for j,nm in enumerate(names):
        y=top+j*rh; cy=y+rh/2; d.text((8,cy-9),nm,font=FB,fill=(40,40,40)); d.line([lw,cy,Wd-14,cy],fill=(190,190,190))
        d.text((lw-14,y+4),'R',font=F,fill=BLUr); d.text((lw-14,y+rh-22),'L',font=F,fill=ORGr)
        for i,r in enumerate(rows):
            x=r[j+1]; L=(rh/2-6)*x/mx; cx=lw+i*cw+cw/2
            d.rectangle([cx-cw*0.28,min(cy,cy-L),cx+cw*0.28,max(cy,cy-L)],fill=BLUr if x>0 else ORGr)
    tot=[sum(r[k] for r in rows) for k in (1,2)]
    return im
EX=[(221,'Left','right','A  Right lateral compared with the frontal view. Predicted right side, probability '+pphoto(X['221_Left']['z'])),
    (115,'Right','left','B  Left lateral compared with the frontal view. Predicted left side, probability '+pphoto(X['115_Right']['z']))]
PW=640; blocks=[]
for p,v,side,title in EX:
    lat,lc=lateral(p,v); keys=set(lc)
    fr,fc=frontal(p,keys)
    rimg=res[(p,v)]['img'].copy()
    for f,pts in all_lat(p,v).items():
        col=tuple(int(x) for x in (BLU if cor(f)//10 in (1,4) else ORG))
        cv2.polylines(rimg,pts,True,col,4,cv2.LINE_AA)
    raw=Image.fromarray(rimg[:,:,::-1])
    shd=shade(p,v)
    lsc=PW/lat.width; lat=lat.resize((PW,int(lat.height*lsc))); raw=raw.resize(lat.size); shd=shd.resize(lat.size)
    ar=lat.height/lat.width; ch=int(fr.width*ar); cy=np.mean([(a_+b_)/2 for x,a_,b_ in fc.values()]); top=int(np.clip(cy-ch/2,0,fr.height-ch))
    fr=fr.crop((0,top,fr.width,top+ch)); fc={f:(x,a_-top,b_-top) for f,(x,a_,b_) in fc.items()}
    fsc=PW/fr.width; fr=fr.resize((PW,lat.height)); label(fr,[(str(f),x*fsc,a_*fsc,b_*fsc,f//10 in (1,2)) for f,(x,a_,b_) in fc.items()],fnt(1,13),4)
    LL=[(str(f),x*lsc,a_*lsc,b_*lsc,f//10 in (1,2)) for f,(x,a_,b_) in lc.items()]; label(lat,LL,fnt(1,14)); label(raw,LL,fnt(1,14)); label(shd,LL,fnt(1,14))
    if p==115:
        gx,gy=GEM['Center']; sF=PW/res[(p,v)]['img'].shape[1]*0+fsc
        jewel(fr,gx*fsc,(gy-top)*fsc,gx*fsc-10,(gy-top)*fsc-122,fnt(1,14))
        gx,gy=GEM[v]; jewel(raw,gx*lsc,gy*lsc,gx*lsc+40,gy*lsc-150,fnt(1,14))
    F=fnt(1,22); badge(fr,'R',8,8,BLUr,F); badge(fr,'L',PW-36,8,ORGr,F)
    t=('RIGHT SIDE' if side=='right' else 'LEFT SIDE')
    for im_ in (raw,lat,shd): badge(im_,t,PW-F.getlength(t)-26,8,BLUr if side=='right' else ORGr,F)
    H=lat.height
    blk=Image.new('RGB',(2*PW+12,40+2*(24+H)+10),'white'); d=ImageDraw.Draw(blk)
    d.text((6,8),title,font=fnt(1,20),fill=(25,25,25))
    sub=fnt(0,15); y1=42; y2=42+24+H+10
    d.text((6,y1),'Frontal view',font=sub,fill=(60,60,60)); d.text((PW+18,y1),'Lateral view, corrected numbers',font=sub,fill=(60,60,60))
    d.text((6,y2),'Anatomy, regions matching the frontal right or left tooth',font=sub,fill=(60,60,60)); d.text((PW+18,y2),'Shade, teeth matching the frontal right or left tooth',font=sub,fill=(60,60,60))
    blk.paste(fr,(0,y1+22)); blk.paste(raw,(PW+12,y1+22)); blk.paste(lat,(0,y2+22)); blk.paste(shd,(PW+12,y2+22)); blocks.append(blk)
Wd=blocks[0].width; key=Image.new('RGB',(Wd,240),'white'); d=ImageDraw.Draw(key)
for i in range(300):
    c=-1+2*i/299; col=ORGr if c<0 else BLUr; a=0.15+0.7*abs(c)
    d.line([20+i,14,20+i,36],fill=tuple(int(a*cc+(1-a)*235) for cc in col))
F=fnt(0,15); d.text((20,42),'matches left side',font=F,fill=(40,40,40)); d.text((210,42),'matches right side',font=F,fill=(40,40,40))
TXT=("All incisors, canines and premolars visible in each photograph are outlined and numbered, using corrected FDI numbers. Teeth seen in only one of the two views, such as 23 to 25 in the frontal photograph of A, are not compared. "
"Each tooth in the lateral photograph is compared with the same tooth in the frontal photograph on the patient's right and on the left, using two kinds of evidence. "
"Anatomy covers crown shape, contours, surface texture, wear and restorations, as read by an image recognition model (DINOv2). "
"Shade covers the tooth's value (lightness) and its red and yellow tones, measured relative to the other teeth in the same photograph so that differences in flash and exposure cancel out. "
"In the anatomy image, small areas of each tooth were hidden one at a time to find the areas that drive the match, shown in blue where the tooth resembles the patient's right tooth and orange where it resembles the left. "
"In the shade image, each tooth is filled with the side its shade matches, stronger color meaning stronger evidence. "
"In B, a tooth jewel on 22 can be followed from the frontal to the lateral photograph and confirms which tooth is which. Tooth 22 is the strongest match to the left side in both anatomy and shade, although the call for the photograph as a whole is weak.")
words=TXT.split(); lines=[]; cur=''
for w_ in words:
    t=(cur+' '+w_).strip()
    if F.getlength(t)>Wd-40: lines.append(cur); cur=w_
    else: cur=t
lines.append(cur)
import os
PAPER=os.environ.get('PAPER')
if not PAPER:
    for k,l in enumerate(lines): d.text((20,68+20*k),l,font=F,fill=(50,50,50))
else: key=key.crop((0,0,Wd,66))
H=sum(b.height for b in blocks)+key.height; out=Image.new('RGB',(Wd,H),'white'); y=0
for b in blocks: out.paste(b,(0,y)); y+=b.height
out.paste(key,(0,y)); out.save('fig1_paper.png' if PAPER else 'xai_pixel_v16.png'); print(out.size)
