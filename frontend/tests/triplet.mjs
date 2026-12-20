// Smoke test the three-strength UI on the isolated pilot set only.
import assert from 'node:assert/strict'
import fs from 'node:fs'
import {chromium} from 'playwright-core'
const base='http://127.0.0.1:18276'
const root='../artifacts/backend_checks/week2'
const out=root+'/browser'
const browser=await chromium.launch({channel:process.env.STUDIO_BROWSER||'chrome',headless:true})
const page=await browser.newPage({viewport:{width:1440,height:900},acceptDownloads:true})
const errors=[]
const click=async label=>page.getByText(label,{exact:true}).first().click()
page.on('pageerror',e=>errors.push(e.message))
page.on('response',r=>{if(r.status()>=400)errors.push(r.url()+' '+r.status())})
async function snap(name) {
  await page.waitForTimeout(350)
  await page.locator('main img').evaluateAll(imgs=>Promise.all(imgs.map(im=>im.decode())))
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
  await page.screenshot({path:out+'/'+name+'.png',fullPage:true})
}
try {
  const jobs=await (await page.request.get(base+'/jobs?batch=pilot15')).json()
  assert.equal(jobs.length,5)
  const job=jobs.find(j=>j.params.prompt.startsWith('An old stone'))
  const {id,result}=job
  assert.equal(job.params.mode,'triplet')
  assert.ok(fs.existsSync(root+'/jobs/'+id+'/half.png'))
  fs.mkdirSync(out,{recursive:true})
  await page.goto(base+'/#/studio/'+id)
  await page.locator('.figures.triple').waitFor()
  assert.equal(await page.locator('.modes,#reference-strength').count(),0)
  assert.equal(await page.locator('.figures img').count(),3)
  await snap('workbench')
  await click('进入评测')
  await page.locator('.semantic tbody').waitFor()
  const values=await page.locator('.semantic tbody tr td:nth-child(2)').allTextContents()
  assert.deepEqual(values,['baseline','half','lora'].map(k=>result.images[k].clip_cosine.toFixed(4)))
  await snap('evaluation')
  await click('基线与 0.5')
  await click('热图')
  assert.equal(await page.locator('.mae strong').innerText(),result.half_metrics.delta.mean_abs_pixel_diff.toFixed(4))
  assert.ok((await page.locator('.figures img').getAttribute('src')).endsWith('target=half'))
  await click('LoRA 1.0')
  assert.ok((await page.locator('.figures img').getAttribute('src')).endsWith('target=lora'))
  await click('滑动')
  await click('LoRA 0.5')
  assert.ok((await page.locator('.swipe img').first().getAttribute('src')).endsWith('images/half'))
  await click('开始盲评')
  await page.locator('.blindpic').first().waitFor()
  const token=page.url().split('/').at(-1)
  const info=await (await page.request.get(base+'/blind/'+token)).json()
  assert.deepEqual(Object.keys(info).sort(),['images','prompt'])
  assert.equal(info.images.length,3)
  assert.ok(!/基线|Baseline|LoRA|CLIP|变化量|0\.5|1\.0/.test(await page.locator('main').innerText()))
  await snap('blind')
  await page.reload()
  await page.locator('.blindpic').first().waitFor()
  assert.deepEqual(await page.locator('.blindpic').evaluateAll(ims=>ims.map(i=>i.getAttribute('src'))),info.images)
  for(let i=0;i<12;i++)await page.locator('.numbers').nth(i).locator('button').nth(i%5).click()
  await page.getByLabel('匿名编号').fill('AUTO-TEST')
  await page.getByLabel('备注').fill('自动化测试，禁止用于正式评价')
  await click('提交并揭晓')
  await page.getByText('评分已保存').waitFor()
  const data=await (await page.request.get(base+'/blind/'+token)).json()
  for(const [i,kind] of data.review.order.entries()){
    assert.deepEqual(Object.values(data.review.ratings[kind]),Array.from({length:4},(_,k)=>(4*i+k)%5+1))
    const shown=await (await page.request.get(base+info.images[i])).body()
    assert.ok(shown.equals(fs.readFileSync(root+'/jobs/'+id+'/'+kind+'.png')))
  }
  await click('返回评测')
  await page.locator('summary').filter({hasText:'AUTO-TEST'}).first().waitFor()
  const download=page.waitForEvent('download')
  await click('导出结果包')
  await (await download).saveAs(out+'/test.zip')
  await page.setViewportSize({width:390,height:844})
  await snap('phone')
  assert.deepEqual(errors,[])
  console.log('PASS',id,token)
}finally{await browser.close()}
