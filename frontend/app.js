'use strict';
const names={purity:'Purity Testing',packet:'Packet Sealing',releasing:'Packet Releasing'};
let token=sessionStorage.getItem('embsys_token')||'';
const downloads=new Map();
async function downloadReport(report,kind){
 const url=kind==='pdf'?report.pdf_url:report.package_url;
 if(downloads.has(url))return;
 downloads.set(url,true);refresh();
 text('#message',kind==='pdf'?'Downloading report…':'Preparing evidence package. Large videos may take a moment…');
 try{
  const response=await fetch(url,{headers:token?{'Authorization':'Bearer '+token}:{}});
  if(response.status===401)document.querySelector('#authentication').hidden=false;
  if(!response.ok){const error=await response.json();throw Error(error.detail||'Download failed');}
  const blob=await response.blob();const objectURL=URL.createObjectURL(blob);
  const link=document.createElement('a');link.href=objectURL;
  link.download=kind==='pdf'?report.filename:report.filename.replace(/\.pdf$/i,'_Evidence.zip');
  document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(objectURL),30000);
  text('#message',kind==='pdf'?'Report downloaded.':'Evidence package downloaded. Extract the ZIP before opening the PDF to play videos.');
 }catch(error){text('#message',error.message);}
 finally{downloads.delete(url);refresh();}
}
function reportCell(report={status:'NONE'}){
 const cell=document.createElement('td');cell.className='report';
 if(report.status==='AVAILABLE'){
  for(const [kind,label,url] of [['pdf','Download PDF',report.pdf_url],['package','Evidence package',report.package_url]]){
   const button=document.createElement('button');button.type='button';button.className='download '+kind;
   button.textContent=downloads.has(url)?'Downloading…':label;button.disabled=downloads.has(url);
   button.title=kind==='pdf'?'Download the final session PDF. For video playback, use the evidence package.':'Download PDF and linked videos together as a ZIP.';
   button.onclick=()=>downloadReport(report,kind);cell.append(button);
  }
 }else{cell.classList.add('muted');cell.textContent=({PREPARING:'Preparing report…',UNAVAILABLE:'Report unavailable'})[report.status]||'—';}
 return cell;
}
async function api(path,options={}) {
 const response=await fetch(path,{...options,headers:{'Content-Type':'application/json',...(token?{'Authorization':'Bearer '+token}:{}),...options.headers}});
 if(response.status===401){document.querySelector('#authentication').hidden=false;throw Error('Enter the access token to connect.');}
 const data=await response.json();if(!response.ok)throw Error(data.detail||'Request failed');return data;
}
function text(selector,value){document.querySelector(selector).textContent=value;}
function description(a){return a?`${a.loan_id} · ${names[a.engine]}`:'None';}
async function refresh(){try{
 const data=await api('/api/state');text('#connection',data.state==='READY'?'Awaiting START':data.state.replaceAll('_',' '));text('#current',description(data.current));text('#next',description(data.next));
 const body=document.querySelector('#queue');body.replaceChildren();const rows=data.queue.filter(a=>a.status!=='CANCELLED');
 document.querySelector('#empty').hidden=rows.length>0;
 for(const [index,a] of rows.entries()){
  const row=document.createElement('tr');for(const value of [index+1,a.loan_id,names[a.engine],a.status.replaceAll('_',' ')]){const cell=document.createElement('td');cell.textContent=value;row.append(cell);}
  const cell=document.createElement('td');if(a.can_remove){const button=document.createElement('button');button.className='remove';button.textContent='Remove';button.onclick=async()=>{try{await api('/api/queue/'+a.id,{method:'DELETE'});await refresh();}catch(e){text('#message',e.message);}};cell.append(button);}row.append(cell,reportCell(a.report));body.append(row);
 }
 for(const box of document.querySelectorAll('[name=engine]')){box.disabled=!data.enabled.includes(box.value);box.parentElement.title=box.disabled?'Awaiting integration acceptance':'';}
 }catch(e){text('#connection','Disconnected');text('#message',e.message);}}
document.querySelector('#enqueue').onsubmit=async event=>{event.preventDefault();const engines=[...document.querySelectorAll('[name=engine]:checked')].map(e=>e.value);try{await api('/api/queue',{method:'POST',body:JSON.stringify({loan_id:document.querySelector('#loan').value.trim(),engines})});text('#message','Activities added to the queue.');await refresh();}catch(e){text('#message',e.message);}};
document.querySelector('#login').onclick=()=>{token=document.querySelector('#token').value;sessionStorage.setItem('embsys_token',token);document.querySelector('#authentication').hidden=true;refresh();};
refresh();setInterval(refresh,1500);
