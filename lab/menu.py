"""Embed the same accessible, offline experiment directory in all viewers."""
from pathlib import Path

CSS = """
#curvePicker{position:relative;margin-left:auto;max-width:100%;font-size:15px}
#curvePicker summary{cursor:pointer;color:#133747;padding:9px 12px;border-radius:7px;font-weight:600}
#curvePicker>summary{border:1px solid #c5d8de;background:white;list-style:none;min-width:160px}
#curvePicker>summary:after{content:"▾";float:right;margin-left:18px}
#curvePicker aside{position:absolute;right:0;top:calc(100% + 5px);z-index:12;background:white;border:1px solid #c8dbdf;border-radius:12px;box-shadow:0 10px 32px #08273829;width:min(320px,88vw);max-height:60vh;overflow:auto;padding:8px}
#curvePicker details{margin:0 0 5px;padding:0;background:#f0f6f6;border-radius:8px}
#curvePicker details div{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:4px;padding:5px}
#curvePicker button{display:block;width:100%;min-width:0;font:inherit;color:#173847;background:white;text-align:left;border:0;padding:8px 11px;min-height:36px}
#curvePicker details button{text-align:center;padding:6px 0}
#curvePicker button:hover,#curvePicker summary:hover{background:#e4f2ef}
#curvePicker button[aria-pressed=true]{background:#00786e;color:white}
#family[hidden]{display:none}
#views{position:relative;letter-spacing:0;font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif;margin:0 0 0 auto;color:#133747;padding:0}
#views summary{cursor:pointer;list-style:none;display:flex;align-items:center;gap:9px;padding:9px 12px;border-radius:7px}
#views summary::-webkit-details-marker{display:none}
#views summary:before{content:"";width:6px;height:6px;border-right:2px solid currentColor;border-bottom:2px solid currentColor;transform:rotate(-45deg)}
#views[open]>summary:before,#views details[open]>summary:before{transform:rotate(45deg)}
#views>summary{background:#f6fbfb;padding:7px 13px}
#views aside{position:absolute;right:0;top:calc(100% + 8px);width:min(295px,93vw);max-height:65vh;overflow:auto;
 background:white;box-shadow:0 10px 36px #08273833;border:1px solid #d6e3e5;border-radius:12px;z-index:20;padding:7px}
#views details{margin:0;padding:0;color:#193d49}
#views details>summary{font-weight:600}
#views details[open]>summary{background:#e5f5f1;color:#036958}
#views summary:hover,#views a:hover{background:#edf4f6}
#views a{display:block;padding:8px 10px 8px 32px;color:#295267;text-decoration:none;border-radius:6px}
#views a:focus-visible,#views summary:focus-visible{outline:2px solid #108175}
@media(max-width:560px){#views aside{position:fixed;right:3vw;top:var(--menu-top,115px)}#views{font-size:13px}}
"""

JS = """
function installCurvePicker(){
 const source=document.getElementById('family');
 if(!source?.dataset.groups)return;
 const picker=document.createElement('details'),title=document.createElement('summary'),panel=document.createElement('aside');
 picker.id='curvePicker';picker.append(title,panel);source.after(picker);source.hidden=true;
 const labels=source.dataset.groups.split('|');
 function sync(){
   const next=source.selectedOptions[0]?.textContent||labels[2];
   if(title.textContent===next && picker.dataset.value===source.value)return;
   title.textContent=next;picker.dataset.value=source.value;
   for(const button of panel.querySelectorAll('button'))button.setAttribute('aria-pressed',String(button.value===source.value));
 }
 function rebuild(){
   panel.replaceChildren();delete picker.dataset.value;
   const groups=new Map();
   for(const opt of source.options){
     const match=/^(peak|wave)([0-9]+)$/.exec(opt.value);
     let parent=panel;
     if(match){
       const key=match[1];
       if(!groups.has(key)){
         const folder=document.createElement('details'),summary=document.createElement('summary'),grid=document.createElement('div');
         folder.append(summary,grid);panel.append(folder);groups.set(key,{folder,summary,grid});
       }
       parent=groups.get(key).grid;
     }
     const button=document.createElement('button');
     button.type='button';button.value=opt.value;button.textContent=match?match[2]:opt.textContent;
     button.title=opt.textContent;button.setAttribute('aria-label',opt.textContent);
     parent.append(button);
   }
   for(const [k,g] of groups)g.summary.textContent=labels[k==='peak'?0:1]+' ('+g.grid.childElementCount+')';
   sync();
 }
 new MutationObserver(rebuild).observe(source,{childList:true});
 source.addEventListener('change',sync);
 source.addEventListener('sync-picker',sync);
 panel.addEventListener('click',e=>{
   const button=e.target.closest('button');if(!button)return;
   source.value=button.value;picker.open=false;title.focus();
   source.dispatchEvent(new Event('change',{bubbles:true}));
 });
 document.addEventListener('pointerdown',e=>{if(!picker.contains(e.target))picker.open=false});
 picker.addEventListener('keydown',e=>{if(e.key==='Escape'){picker.open=false;title.focus()}});
 rebuild();
}
installCurvePicker();
(()=>{
 const tree=document.getElementById('views');
 const adjust=()=>tree.style.setProperty('--menu-top',Math.max(6,tree.querySelector('summary').getBoundingClientRect().bottom+6)+'px');
 tree.addEventListener('toggle',()=>{if(tree.open)adjust()});
 window.addEventListener('resize',adjust);
 document.addEventListener('pointerdown',e=>{if(!tree.contains(e.target))tree.open=false});
 document.addEventListener('keydown',e=>{
  if(e.key==='Escape'&&tree.open){tree.open=false;tree.querySelector('summary').focus()}
 });
 tree.addEventListener('click',e=>{
  const a=e.target.closest('a');if(!a)return;
  tree.open=false;
  if(e.ctrlKey||e.metaKey||e.shiftKey)return;
  if(location.pathname.endsWith('/b1.html')&&a.getAttribute('href')==='b1.html#peak06'){
   e.preventDefault();jump()
  }else if(location.pathname.endsWith('/b1.html')&&a.getAttribute('href')==='b1.html'){
   e.preventDefault();location.hash='';location.reload()
  }
 });
})();
"""


def add_menu(page, series):
    menu = Path(__file__).with_suffix('.html').read_text('utf8')
    group = f'data-series="{series}"'
    assert group in menu
    return (page.replace('@@MENU@@', menu.replace(group, group+' open'))
            .replace('@@MENUCSS@@', CSS).replace('@@MENUJS@@', JS))
