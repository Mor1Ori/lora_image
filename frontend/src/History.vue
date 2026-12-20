<script setup lang="ts">
import {computed,onMounted,ref,onUnmounted,watch} from 'vue'
import {Search,Download,RotateCw,ChevronLeft,ChevronRight,RefreshCw,Image,Trash2} from 'lucide-vue-next'
import {ElDialog,ElMessage} from 'element-plus'
import {api, type Job,exportJob,pending,navigate,showError,dateText,statusLabels} from './api'
const rows=ref<Job[]>([]), batches=ref<string[]>([])
const seed=ref('')
import {models,modelName,taskName,rubricOf,conditionName,isStudioPair} from './api'
const base=ref('')
const status=ref(''),batch=ref(''),q=ref(''),page=ref(1),total=ref(0),jump=ref(''),error=ref(''),busy=ref(false)
let timer:number, revision=0
const size=8
const pages=computed(()=>Math.ceil(total.value/size))
const pageNumbers=computed(()=>{
  const end=pages.value
  if(end<=7)return Array.from({length:end},(_,i)=>i+1)
  if(page.value<=4)return [1,2,3,4,5,0,end]
  if(page.value>=end-3)return [1,0,end-4,end-3,end-2,end-1,end]
  return [1,0,page.value-1,page.value,page.value+1,0,end]
})
type JobPage={items:Job[],total:number}
async function fetchPage(params:URLSearchParams,request:number):Promise<JobPage>{
  const result=await api<JobPage|Job[]>('/jobs?'+params)
  if(!Array.isArray(result))return result
  // Older running servers ignore include_total. Only count metadata until restart.
  let count=Number(params.get('offset'))+result.length
  if(!result.length)count=0
  if(result.length===size||!result.length&&page.value>1){
    params.set('limit','100')
    while(request===revision){
      params.set('offset',String(count))
      const chunk=await api<Job[]>('/jobs?'+params)
      count+=chunk.length
      if(chunk.length<100)break
    }
  }
  return {items:result,total:count}
}
async function reload(){
  const request=++revision
  clearTimeout(timer)
  const params=new URLSearchParams({limit:String(size),offset:String((page.value-1)*size),include_total:'true'})
  if(q.value) params.set('q',q.value)
  if(status.value) params.set('status',status.value)
  if(batch.value) params.set('batch',batch.value)
  if(seed.value) params.set('seed',seed.value)
  if(base.value) params.set('base_model',base.value)
  try{
    const {items:data,total:count}=await fetchPage(params,request)
    if(request!==revision)return
    total.value=count
    if(page.value>Math.max(1,pages.value)){
      page.value=Math.max(1,pages.value)
      reload()
      return
    }
    error.value='';rows.value=data
    if(data.some(pending)||['queued','running'].includes(status.value))timer=window.setTimeout(reload,1600)
  }catch(e){if(request===revision)error.value=(e as Error).message}
}
watch([q,status,batch,seed,base],()=>{page.value=1;total.value=0;jump.value='';clearTimeout(timer);revision++;timer=window.setTimeout(reload,250)})
function turn(n:number){
  if(!Number.isInteger(n)||n<1||n>pages.value)return
  jump.value=''
  if(page.value===n)return
  page.value=n
  reload()
}
const deleting=ref<Job|null>(null)
async function removeRecord(){
  const job=deleting.value
  if(!job||pending(job)||busy.value)return
  busy.value=true
  try{
    const response=await fetch('/jobs/'+job.id,{method:'DELETE'})
    if(response.status===405)throw new Error('请重启工作台服务以启用删除功能')
    if(!response.ok&&response.status!==404){
      const body=await response.json().catch(()=>({}))
      throw new Error(body.detail||'删除失败，请稍后重试')
    }
    deleting.value=null
    if(localStorage.getItem('studio:last')===job.id)localStorage.removeItem('studio:last')
    if(response.status===404)ElMessage.info('该记录已不存在')
    else if((await response.json()).files_removed)ElMessage.success('已删除这条记录')
    else ElMessage.warning('记录已删除，部分本地文件未能清理')
    jump.value=''
    await reload()
    batches.value=await api<string[]>('/batches')
    if(batch.value&&!batches.value.includes(batch.value))batch.value=''
  }catch(e){showError(e)}finally{busy.value=false}
}
async function repeat(job:Job){
  busy.value=true
  try{const next=await api<Job>('/jobs/'+job.id+'/retry',{});navigate('studio',next.id)}
  catch(e){showError(e)}finally{busy.value=false}
}
onMounted(()=>{reload();api<string[]>('/batches').then(data=>batches.value=data).catch(showError)})
onUnmounted(()=>{clearTimeout(timer);revision++})
</script>
<template>
  <div class="page-title"><h1>历史记录</h1><button class="outline" @click="reload"><RefreshCw/>刷新</button></div>
  <section class="panel data">
    <div class="filters">
      <label class="group"><Search/><input v-model="q" placeholder="搜索提示词或任务 ID" aria-label="搜索记录"></label>
      <select v-model="batch" aria-label="实验批次"><option value="">全部批次</option><option v-for="b in batches" :key="b">{{b}}</option></select>
      <select v-model="base" aria-label="底模筛选"><option value="">全部底模</option><option v-for="m in models" :key="m.id" :value="m.id">{{m.name}}</option></select>
      <select v-model="seed" aria-label="随机种子"><option value="">全部种子</option><option v-for="s in ['42','123','2026']" :value="s" :key="s">Seed {{s}}</option></select>
      <select v-model="status" aria-label="任务状态"><option value="">全部状态</option><option v-for="(v,k) in statusLabels" :value="k" :key="k">{{v}}</option></select>
    </div>
    <p v-if="error" class="alert">{{error}}</p>
    <div v-else-if="!rows.length" class="empty"><Image/>暂无匹配记录<button class="outline" @click="navigate('studio')">去生成图片</button></div>
    <div v-else>
      <article v-for="j in rows" :key="j.id" class="record">
        <button class="thumbs" @click="navigate('studio',j.id)" title="打开生成记录">
          <template v-if="j.result"><img v-for="(img,k) in j.result.images" :key="k" :src="img?.url" :alt="conditionName(k,rubricOf(j.params),img?.scale)"></template>
          <Image v-else/>
        </button>
        <div class="record-info">
          <div class="row gap"><b>{{taskName(j.params)}}</b><small>{{modelName(j.params.base_model)}} · {{dateText(j.created_at)}}</small><span v-if="j.params.batch" class="batch">{{j.params.batch}}</span></div>
          <p :title="j.params.prompt">{{j.params.prompt}}</p><small :title="j.id">#{{j.id.slice(0,8)}}　Seed {{j.params.seed}}　{{j.params.steps}} 步　CFG {{j.params.guidance_scale}}</small>
          <p class="failure" v-if="j.error">{{j.error}}</p>
        </div>
        <span :class="j.status==='succeeded'?'done':'hint'">{{statusLabels[j.status]}}{{pending(j)?' '+j.progress+'%':''}}</span>
        <div class="actions">
          <button class="text" @click="navigate('studio',j.id)">{{pending(j)?'查看进度':'复用参数'}}</button>
          <button v-if="j.result" class="outline" @click="navigate('evaluation',j.id)">评测</button>
          <button class="outline icon" v-if="!pending(j)&&isStudioPair(j.params)" :title="j.result?'按原参数复跑':'重试'" :disabled="busy" @click="repeat(j)"><RotateCw/></button>
          <button class="outline icon" v-if="j.result" title="导出结果包" @click="exportJob(j)"><Download/></button>
          <button class="outline icon remove-record" :disabled="busy||pending(j)" :title="pending(j)?'任务结束后可删除':'删除记录'" :aria-label="'删除记录 '+j.id.slice(0,8)" @click="deleting=j"><Trash2/></button>
        </div>
      </article>
    </div>
    <div v-if="pages&&!error" class="pager" role="navigation" aria-label="历史记录分页">
      <span class="page-count">共 {{total}} 条 · {{pages}} 页</span>
      <div class="page-list">
        <button class="outline icon" :disabled="page===1" aria-label="上一页" @click="turn(page-1)"><ChevronLeft/></button>
        <template v-for="(n,i) in pageNumbers" :key="n||'gap'+i">
          <button v-if="n" class="outline" :aria-current="page===n?'page':undefined" :aria-label="'第 '+n+' 页'" @click="turn(n)">{{n}}</button>
          <span v-else aria-hidden="true">…</span>
        </template>
        <button class="outline icon" :disabled="page===pages" aria-label="下一页" @click="turn(page+1)"><ChevronRight/></button>
      </div>
      <form v-if="pages>1" class="page-jump" @submit.prevent="turn(Number(jump))">
        <label for="history-page">跳至</label>
        <input id="history-page" v-model="jump" type="number" inputmode="numeric" min="1" :max="pages" required :placeholder="String(page)" aria-label="跳转页码">
        <span>页</span><button class="outline">前往</button>
      </form>
    </div>
  </section>
  <ElDialog :model-value="!!deleting" title="删除这条记录？" width="min(420px, 92vw)" align-center
    :show-close="!busy" :close-on-click-modal="false" :close-on-press-escape="!busy" @close="deleting=null">
    <template v-if="deleting">
      <b>#{{deleting.id.slice(0,8)}} · {{dateText(deleting.created_at)}} · {{taskName(deleting.params)}}</b>
      <p class="remove-prompt">{{deleting.params.prompt}}</p>
      <p>此操作会永久删除该任务的本地图片和评分，盲评链接也会失效。已导出的文件不受影响。</p>
    </template>
    <template #footer>
      <button class="outline" :disabled="busy" @click="deleting=null">取消</button>
      <button class="primary remove-confirm" :disabled="busy" @click="removeRecord">{{busy?'正在删除':'确认删除'}}</button>
    </template>
  </ElDialog>
</template>
<style scoped>
.record .actions{gap:6px}
.record .remove-record{color:#ac3d34}
.record .remove-record:hover:not(:disabled){background:#fff2f0;color:#9f3029;border-color:#edb7b0}
.remove-prompt{margin:10px 0 14px;overflow-wrap:anywhere;max-height:7em;overflow:auto;color:var(--muted)}
.remove-confirm{background:#b3382f;margin-left:10px}
.remove-confirm:hover:not(:disabled){background:#962b23}
@media(min-width:961px){.record{grid-template-columns:140px minmax(0,1fr) 96px 282px}}
</style>
