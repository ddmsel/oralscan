# Figure 1, patient level: right lateral | frontal | left lateral, with anatomy and shade rows.
import os
src=open('fig2.py').read().split("EX=[")[0]
src=src.replace('side_photo_calib.json','side_photo_calib_no265.json').replace('side_xai.json','side_xai_no265.json')
exec(src)
res.update(pickle.load(open('occl2.pkl','rb')))
A={}
for a in json.load(open(W+'/study/v13/side_xai.json')).items(): pass
PATS=[(221,'A'),(115,'B')]
ORIENT={(221,'Left'):'right',(221,'Right'):'left',(115,'Left'):'right',(115,'Right'):'left'}
def pband(zs):   # patient-level accuracy by band of combined score (from the 997-patient rerun, 265 excluded)
    z=abs(sum(zs))/np.sqrt(2)
    return '>99%' if z>=3 else '96%' if z>=2 else '94%' if z>=1 else '81%'
CW=640; GAP=12
def lat_raw(p,v):
    rimg=res[(p,v)]['img'].copy()
    for f,pts in all_lat(p,v).items():
        col=tuple(int(x) for x in (BLU if cor(f)//10 in (1,4) else ORG)); cv2.polylines(rimg,pts,True,col,4,cv2.LINE_AA)
    return Image.fromarray(rimg[:,:,::-1])
blocks=[]; supp=[]
for p,letter in PATS:
    files={ORIENT[(p,'Left')]:'Left',ORIENT[(p,'Right')]:'Right'}
    cols={}
    for side in ('right','left'):
        v=files[side]; ov,lc=lateral(p,v); raw=lat_raw(p,v); shd=shade(p,v)
        sc=CW/ov.width; ov=ov.resize((CW,int(ov.height*sc))); raw=raw.resize(ov.size); shd=shd.resize(ov.size)
        LL=[(str(f),x*sc,a_*sc,b_*sc,f//10 in (1,2)) for f,(x,a_,b_) in lc.items()]
        for im_ in (raw,ov,shd): label(im_,LL,fnt(1,14))
        if p==115 and v=='Right': gx,gy=GEM['Right']; jewel(raw,gx*sc,gy*sc,gx*sc+40,gy*sc-150,fnt(1,14))
        cols[side]=[raw,ov,shd,v,X[f'{p}_{v}']['z']]
    H=min(cols['right'][0].height,cols['left'][0].height)
    for side in ('right','left'):
        for k in range(3):
            im_=cols[side][k]; o=(im_.height-H)//2; im_=im_.crop((0,o,CW,o+H))
            t='RIGHT SIDE' if side=='right' else 'LEFT SIDE'; F=fnt(1,22)
            badge(im_,t,(CW-F.getlength(t)-26) if side=='left' else 8,8,BLUr if side=='right' else ORGr,F); cols[side][k]=im_
    fr,fc=frontal(p,None)
    ar=H/CW; ch=int(fr.width*ar); cy=np.mean([(a_+b_)/2 for x,a_,b_ in fc.values()]); top=int(np.clip(cy-ch/2,0,fr.height-ch))
    fr=fr.crop((0,top,fr.width,top+ch)); fc={f:(x,a_-top,b_-top) for f,(x,a_,b_) in fc.items()}
    fsc=CW/fr.width; fr=fr.resize((CW,H)); label(fr,[(str(f),x*fsc,a_*fsc,b_*fsc,f//10 in (1,2)) for f,(x,a_,b_) in fc.items()],fnt(1,13),4)
    if p==115: gx,gy=GEM['Center']; jewel(fr,gx*fsc,(gy-top)*fsc,gx*fsc-10,(gy-top)*fsc-122,fnt(1,14))
    F=fnt(1,22); badge(fr,'R',8,8,BLUr,F); badge(fr,'L',CW-36,8,ORGr,F)
    # centre panels: per-photo and patient-level summary, and colour key
    def chip(d,x,y,txt,col,F):
        tw=F.getlength(txt); d.rounded_rectangle([x,y,x+tw+18,y+F.size+12],radius=6,fill=col); d.text((x+9,y+5),txt,font=F,fill='white'); return x+tw+18
    zr,zl=cols['right'][4],cols['left'][4]
    c1=Image.new('RGB',(CW,H),(246,246,246)); d=ImageDraw.Draw(c1)
    FT=fnt(1,23); FH=fnt(1,16); FB=fnt(0,19); FC=fnt(1,17); FS=fnt(0,15)
    d.text((24,18),'Audit result',font=FT,fill=(30,30,30))
    X0,X1,X2,X3=24,165,350,505
    y=62
    for x,t in ((X0,'Photograph'),(X1,'IOP-Compass label'),(X3,'Confidence')): d.text((x,y+20),t,font=FH,fill=(110,110,110))
    d.text((X2,y),'Machine learning',font=FH,fill=(110,110,110)); d.text((X2,y+20),'audit',font=FH,fill=(110,110,110))
    d.line([24,y+46,CW-24,y+46],fill=(205,205,205))
    y+=58
    for side,(lab,z) in (('right',(cols['right'][3],zr)),('left',(cols['left'][3],zl))):
        d.text((X0,y+5),('Right' if side=='right' else 'Left')+' lateral',font=FB,fill=(40,40,40))
        chip(d,X1,y,lab,ORGr if lab=='Left' else BLUr,FC)
        chip(d,X2,y,'Right' if side=='right' else 'Left',BLUr if side=='right' else ORGr,FC)
        d.text((X3,y+5),pphoto(z),font=FB,fill=(40,40,40)); y+=44
    d.line([24,y,CW-24,y],fill=(205,205,205)); y+=16
    d.text((X0,y),'Patient',font=fnt(1,21),fill=(30,30,30)); d.text((X1,y),'Both side labels reversed',font=fnt(1,21),fill=(30,30,30)); d.text((X3,y),pband([zr,zl]),font=fnt(1,21),fill=(30,30,30))
    y+=48
    y-=6
    for t in ('Confidence is how often calls of this strength were correct across','the dataset. The patient result combines both lateral photographs.'):
        d.text((X0,y),t,font=fnt(0,14),fill=(100,100,100)); y+=19
    y+=12; kx=X0; kw=CW-2*X0
    for i in range(kw):
        c=-1+2*i/(kw-1); col=BLUr if c<0 else ORGr; a=0.15+0.7*abs(c); d.line([kx+i,y,kx+i,y+20],fill=tuple(int(a*cc+(1-a)*235) for cc in col))
    FK=fnt(1,17); d.text((kx,y+25),'matches right side',font=FK,fill=(40,40,40)); d.text((kx+kw-FK.getlength('matches left side'),y+25),'matches left side',font=FK,fill=(40,40,40))
    print('card bottom',y+48,'H',H)
    key=Image.new('RGB',(CW,H),'white'); d=ImageDraw.Draw(key)
    for i in range(440):
        c=-1+2*i/439; col=BLUr if c<0 else ORGr; a=0.15+0.7*abs(c); d.line([100+i,H//2-30,100+i,H//2+10],fill=tuple(int(a*cc+(1-a)*235) for cc in col))
    FK=fnt(1,20); d.text((100,H//2+18),'matches right side',font=FK,fill=(40,40,40)); d.text((540-FK.getlength('matches left side'),H//2+18),'matches left side',font=FK,fill=(40,40,40))
    d.text((100,H//2-92),'Each lateral tooth compared with the',font=fnt(0,18),fill=(60,60,60)); d.text((100,H//2-68),'same patient’s frontal teeth',font=fnt(0,18),fill=(60,60,60))
    Wt=3*CW+2*GAP; sub=fnt(1,21)
    def make(rows,title):
        blk=Image.new('RGB',(Wt,50+len(rows)*(32+H)+len(rows)*10),'white'); d=ImageDraw.Draw(blk)
        d.text((6,10),title,font=fnt(1,26),fill=(25,25,25)); y=50
        for t1,t2,t3,i1,i2,i3 in rows:
            for k,(t,im) in enumerate(((t1,i1),(t2,i2),(t3,i3))):
                x=k*(CW+GAP); d.text((x+4,y),t,font=sub,fill=(60,60,60)); blk.paste(im,(x,y+30))
            y+=30+H+12
        return blk
    blocks.append(make([('Right lateral, corrected numbers','Frontal view','Left lateral, corrected numbers',cols['right'][0],fr,cols['left'][0]),
          ('Right lateral, anatomy','',"Left lateral, anatomy",cols['right'][1],c1,cols['left'][1])],f"{letter}  Patient {p}"))
    supp.append(make([('Right lateral, shade','','Left lateral, shade',cols['right'][2],key,cols['left'][2])],f"{letter}  Patient {p}"))
def stack(bl,keyrow):
    Wt=bl[0].width; parts=bl+([keyrow] if keyrow else [])
    out=Image.new('RGB',(Wt,sum(b.height for b in parts)+10),'white'); y=0
    for b in parts: out.paste(b,(0,y)); y+=b.height
    return out.resize((2244,int(out.height*2244/out.width)),Image.LANCZOS)
Wt=blocks[0].width; kr=Image.new('RGB',(Wt,110),'white'); d=ImageDraw.Draw(kr)
for i in range(440):
    c=-1+2*i/439; col=BLUr if c<0 else ORGr; a=0.15+0.7*abs(c); d.line([20+i,14,20+i,50],fill=tuple(int(a*cc+(1-a)*235) for cc in col))
FK=fnt(1,22); d.text((20,58),'matches right side',font=FK,fill=(40,40,40)); d.text((460-FK.getlength('matches left side'),58),'matches left side',font=FK,fill=(40,40,40))
o=stack(blocks,None); o.save('fig1_patient.png'); print(o.size)
o=stack(supp,None); o.save('figS1_shade.png'); print(o.size)
