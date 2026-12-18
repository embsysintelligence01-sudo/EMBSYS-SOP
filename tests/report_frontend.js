// Browser behavior without a camera, desktop, or production loan records.
'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
class Element{
 constructor(tag='div'){this.tag=tag;this.children=[];this.textContent='';this.hidden=false;this.classList={add:()=>{}};}
 append(...items){this.children.push(...items);}
 replaceChildren(...items){this.children=items;}
 remove(){this.removed=true;}
 click(){this.clicked=true;}
}
const elements=new Map();
for(const id of ['queue','authentication','message','connection','current','next','empty','enqueue','loan','login','token'])elements.set('#'+id,new Element());
const report={status:'AVAILABLE',filename:'TEST_Pledge_Report.pdf',pdf_url:'/api/reports/session/pdf',package_url:'/api/reports/session/package'};
const rows=[
 {loan_id:'TEST',engine:'purity',status:'COMPLETED',report},
 {loan_id:'TEST',engine:'packet',status:'COMPLETED',report},
 {loan_id:'OTHER',engine:'purity',status:'COMPLETED',report:{status:'PREPARING'}},
 {loan_id:'PENDING',engine:'purity',status:'PENDING',can_remove:true},
 {loan_id:'FAILED',engine:'purity',status:'COMPLETED',report:{status:'UNAVAILABLE'}},
];
const requests=[];
const body=new Element('body');
const context={
 document:{querySelector:id=>elements.get(id),querySelectorAll:()=>[],createElement:tag=>new Element(tag),body},
 sessionStorage:{getItem:()=> 'test-token',setItem:()=>{}},
 fetch:async(path,options)=>{requests.push({path,options});return path==='/api/state'?{ok:true,json:async()=>({state:'IDLE',current:null,next:null,queue:rows,enabled:['purity','packet','releasing']})}:{ok:true,blob:async()=>({})};},
 URL:{createObjectURL:()=> 'blob:test',revokeObjectURL:()=>{}},setInterval:()=>{},setTimeout:()=>{},console,
};
vm.createContext(context);
vm.runInContext(fs.readFileSync('frontend/app.js','utf8'),context);
async function settle(){for(let i=0;i<10;i++)await Promise.resolve();}
(async()=>{
 await settle();
 let table=elements.get('#queue').children;
 assert.equal(table.length,5);assert.equal(table[0].children.length,6);
 assert.equal(table[0].children[5].children[0].textContent,'Download PDF');
 assert.equal(table[2].children[5].textContent,'Preparing report…');
 assert.equal(table[3].children[4].children[0].textContent,'Remove');
 assert.equal(table[3].children[5].textContent,'—');
 assert.equal(table[4].children[5].textContent,'Report unavailable');
 await table[0].children[5].children[0].onclick();await settle();
 assert.equal(body.children.at(-1).download,'TEST_Pledge_Report.pdf');
 table=elements.get('#queue').children;
 await table[1].children[5].children[1].onclick();await settle();
 assert.equal(body.children.at(-1).download,'TEST_Pledge_Report_Evidence.zip');
 for(const request of requests.filter(r=>r.path!=='/api/state')){
  assert.equal(request.options.headers.Authorization,'Bearer test-token');assert.ok(!request.path.includes('test-token'));
 }
 assert.ok(elements.get('#message').textContent.includes('Extract the ZIP'));
 console.log('Frontend report states and authenticated PDF/package downloads passed.');
})().catch(error=>{console.error(error);process.exitCode=1;});
