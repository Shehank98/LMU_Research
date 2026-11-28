"""Make every animation on the deck start automatically and loop (PowerPoint: Start Automatically, Loop until Stopped)."""
import re, sys, zipfile, io
DUR = {'pipeline': 10000, 'gradcam': 13000, 'eaa': 17500, 'neuroscan': 16000}
src, dst = sys.argv[1], sys.argv[2]
zin = zipfile.ZipFile(src)
zout = zipfile.ZipFile(dst, 'w', zipfile.ZIP_DEFLATED)
for item in zin.infolist():
    data = zin.read(item.filename)
    if re.match(r'ppt/slides/slide\d+\.xml$', item.filename):
        s = data.decode('utf-8')
        m = re.search(r'<p:cNvPr id="(\d+)" name="(\w+) animation"', s)
        if m and '<p:timing' not in s:
            spid, d = m.group(1), DUR[m.group(2)]
            t = (f'<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
                 f'<p:par><p:cTn id="2" fill="hold"><p:stCondLst><p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst>'
                 f'<p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
                 f'<p:par><p:cTn id="4" presetID="1" presetClass="mediacall" presetSubtype="0" fill="hold" nodeType="afterEffect"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
                 f'<p:cmd type="call" cmd="playFrom(0.0)"><p:cBhvr><p:cTn id="5" dur="{d}" fill="hold"/><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:cmd>'
                 f'</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>'
                 f'<p:video><p:cMediaNode vol="80000"><p:cTn id="6" repeatCount="indefinite" fill="hold" display="0"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst></p:cTn>'
                 f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cMediaNode></p:video>'
                 f'</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>')
            for anchor in ('</p:transition>', '</p:clrMapOvr>', '</p:cSld>'):
                if anchor in s:
                    s = s.replace(anchor, anchor + t, 1)
                    break
            print('autoplay + loop:', item.filename, m.group(2))
        data = s.encode('utf-8')
    zout.writestr(item, data)
zout.close()
