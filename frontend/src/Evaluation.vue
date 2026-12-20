<script setup lang="ts">
import {computed,onMounted,ref} from 'vue'
import {ArrowLeft, Download, EyeOff, BarChart3, Copy, History, ClipboardCheck, ScanText} from 'lucide-vue-next'
import {ElMessage} from 'element-plus'
import Preview from './Preview.vue'
import {modelName,isStudioPair} from './api'
import {api,reviewAxes,rubricOf,conditionName,exportJob,showError,navigate,dateText,type Job,type Metrics,type Review} from './api'
const props=defineProps<{id:string}>()
const job=ref<Job>(), reviews=ref<Review[]>([]), metrics=ref<Metrics>(), loading=ref(true)
const error=ref(''),busy=ref(false),link=ref('')
const names:Record<string,string>={brightness:'亮度',contrast:'对比度',saturation:'饱和度',edge_strength:'边缘强度'}
const target=ref<'half'|'lora'|'ink'|'background'>('lora')
const adapterAlias=computed(()=>{
  const params=job.value?.params
  if(!params || params.mode==='baseline' || params.mode==='styles' || params.mode==='ghibli_compare')return ''
  return params.style==='ink'?'lora_image_waterink_r8_s2000':'lora_image_ghibli_r8_s2000'
})
const axes=computed(()=>reviewAxes(job.value?rubricOf(job.value.params):'ghibli'))
const m=computed(()=>{
  const r=job.value?.result
  if(target.value==='background')return r?.background_metrics
  if(target.value==='ink')return r?.ink_metrics
  return target.value==='half'?r?.half_metrics:metrics.value
})
const clip=computed(()=>{
  const images=job.value?.result?.images
  if(!images)return []
  const base=images.baseline?.clip_cosine
  return (['baseline','half','lora','ink','background'] as const).flatMap(kind=>{
    const img=images[kind]
    if(!img || img.clip_cosine==null)return []
    return [{
      name:conditionName(kind,rubricOf(job.value!.params),img.scale),
      value:img.clip_cosine,
      delta:kind==='baseline'||base==null?null:img.clip_cosine-base,
    }]
  })
})
function fmt(x:number,sign=false){return (sign&&x>0?'+':'')+x.toFixed(4)}
async function load(){
  try{
    const last=localStorage.getItem('studio:last')
    if(props.id)job.value=await api<Job>('/jobs/'+props.id)
    else {
      const list=await api<Job[]>('/jobs?status=succeeded&limit=100')
      job.value=list.find(j=>j.id===last&&isStudioPair(j.params))??list.find(j=>isStudioPair(j.params))
    }
    const j=job.value
    if(!j?.result)return
    if(['pair','triplet','styles','ghibli_compare'].includes(j.params.mode)) metrics.value=j.result.metrics??(await api<{metrics:Metrics}>('/jobs/'+j.id+'/metrics')).metrics
    reviews.value=await api('/jobs/'+j.id+'/reviews')
  }catch(e){error.value=(e as Error).message}
  finally{loading.value=false}
}
async function begin(copy=false){
  if(!job.value)return
  busy.value=true
  try{
    const {token}=await api<{token:string}>('/jobs/'+job.value.id+'/blind',{})
    if(!copy){navigate('blind',token);return}
    link.value=location.origin+'/#/blind/'+token
    try{await navigator.clipboard.writeText(link.value);ElMessage.success('已复制本机盲评链接')}catch{ElMessage.info('请手动复制下方链接')}
  }catch(e){showError(e)}
  finally{busy.value=false}
}
onMounted(load)
</script>
<template>
  <div class="page-title">
    <h1>对照评测</h1>
    <div class="actions">
      <button class="outline" @click="navigate('history')"><History/>选择记录</button>
      <button class="primary" v-if="job?.result" @click="exportJob(job)"><Download/>导出结果包</button>
    </div>
  </div>
  <div v-if="loading" class="panel empty">正在读取评测数据…</div>
  <div v-else-if="error || !job?.result" class="panel empty">{{error||'尚无可评测的结果，先完成一次生成。'}}<button class="outline" @click="navigate('studio')">前往生成工作台</button></div>
  <div class="evaluation" v-else>
    <div class="stack">
      <section class="panel output">
        <Preview :job="job" v-model:target="target"/>
        <p class="prompt-text">{{job.params.prompt}}</p>
        <p v-if="job.params.reference_strength" class="reference-info">第三方 LoRA · {{job.params.style==='ink'?'墨心':'GHIBLI_Background'}} · 以基线图重绘，幅度 {{job.params.reference_strength}}，共 {{job.result.model.redraw_steps}} 步。</p>
        <div class="row wrap"><div class="meta"><span>{{modelName(job.params.base_model)}}</span><span>Seed {{job.params.seed}}</span><span>{{job.params.steps}} 步</span><span>CFG {{job.params.guidance_scale}}</span><span>{{dateText(job.created_at)}}</span></div>
          <button class="text" @click="navigate('studio',job.id)"><ArrowLeft/>复用参数</button>
        </div>
        <details><summary>实验参数与模型版本</summary><dl class="details">
          <dt>任务 ID</dt><dd>{{job.id}}</dd><dt v-if="job.parent_id">来源任务</dt><dd v-if="job.parent_id">{{job.parent_id}}</dd>
          <template v-if="job.params.prompt_policy && job.params.prompt_policy!=='original'">
            <dt>提示词策略</dt><dd>仅 LoRA 侧增强风格，CLIP 统一使用原始提示词</dd>
          </template>
          <dt>负向提示词</dt><dd>{{job.params.negative_prompt||'无'}}</dd>
          <template v-if="job.params.reference_strength">
            <dt>第三方重绘</dt><dd>img2img · {{job.params.reference_strength}} · {{job.result.model.redraw_steps}} 步</dd>
          </template>
          <dt>底模</dt><dd>{{job.result.model.model_id}}</dd><dt>版本</dt><dd>{{String(job.result.model.revision).slice(0,8)}}</dd>
          <template v-if="adapterAlias">
            <dt>适配器</dt><dd>{{adapterAlias}}</dd>
          </template>
          <template v-if="job.result.clip_model">
            <dt>CLIP 模型</dt><dd>{{job.result.clip_model.model}}</dd>
            <dt>CLIP 版本</dt><dd>{{String(job.result.clip_model.revision).slice(0,8)}}</dd>
          </template>
          <template v-if="job.result.model.vae">
            <dt>VAE</dt><dd>{{job.result.model.vae==='checkpoint'?'底模内置':job.result.model.vae}}</dd>
          </template>
          <template v-if="job.result.model.background_lora">
            <dt>第三方适配器</dt><dd>GHIBLI_Background · {{job.result.model.background_lora}}</dd>
          </template>
          <template v-if="job.result.model.ink_lora">
            <dt>水墨适配器</dt><dd>{{job.result.model.ink_lora}} · {{job.result.images.ink?.scale}}</dd>
          </template>
          <dt>推理配置</dt><dd>{{job.result.model.scheduler}} · {{job.result.model.dtype}} · 512 × 512</dd>
          <dt>硬件</dt><dd>{{job.result.model.gpu}}</dd>
          <template v-for="(img,key) in job.result.images" :key="key"><dt>{{conditionName(key,rubricOf(job.params),img?.scale)}}</dt><dd v-if="img">{{img.seconds.toFixed(2)}} s · {{(img.peak_cuda_allocated_bytes/1024**3).toFixed(2)}} GiB</dd></template>
        </dl></details>
      </section>
      <section class="panel data semantic">
        <h2><ScanText/>图文一致性 <small>CLIP · 余弦相似度</small></h2>
        <template v-if="clip.length">
          <table><thead><tr><th>生成条件</th><th>图文相似度</th><th>相对基线</th></tr></thead>
            <tbody><tr v-for="s in clip" :key="s.name">
              <td>{{s.name}}</td><td>{{fmt(s.value)}}</td>
              <td :class="s.delta==null?'':s.delta>=0?'positive':'negative'">{{s.delta==null?'—':fmt(s.delta,true)}}</td>
            </tr></tbody>
          </table>
          <p class="hint">取值范围 −1 至 1。数值越高，图像与提示词在 CLIP 特征空间中越接近。请另行检查风格、数量和空间关系。</p>
        </template>
        <p class="hint" v-else>{{job.result.clip_error?'评分失败 · '+job.result.clip_error:'这条历史记录未计算 CLIP 分数。复跑可获取新评分。'}}</p>
      </section>
    </div>
    <div class="stack">
      <section class="panel data">
        <h2><BarChart3/>图像变化指标</h2>
        <div class="segment" v-if="job.params.mode==='triplet'">
          <button :class="{selected:target==='half'}" @click="target='half'">基线与 0.5</button>
          <button :class="{selected:target==='lora'}" @click="target='lora'">基线与 1.0</button>
        </div>
        <div class="segment" v-if="job.params.mode==='ghibli_compare'">
          <button :class="{selected:target==='lora'}" @click="target='lora'">基线与自训版</button>
          <button :class="{selected:target==='background'}" @click="target='background'">基线与第三方版</button>
        </div>
        <div class="segment" v-if="job.params.mode==='styles'">
          <button :class="{selected:target==='lora'}" @click="target='lora'">基线与吉卜力</button>
          <button :class="{selected:target==='ink'}" @click="target='ink'">基线与水墨</button>
        </div>
        <template v-if="m">
          <div class="mae">像素平均绝对差<strong>{{fmt(m.delta.mean_abs_pixel_diff)}}</strong></div>
          <table><thead><tr><th>属性</th><th>基线</th><th>{{conditionName(target,rubricOf(job.params),job.result.images[target]?.scale)}}</th><th>变化量</th></tr></thead>
            <tbody><tr v-for="(name,key) in names" :key="key"><td>{{name}}</td><td>{{fmt(m.baseline[key])}}</td><td>{{fmt(m.lora[key])}}</td><td>{{fmt(m.delta[key],true)}}</td></tr></tbody>
          </table>
          <p class="hint">变化量为 LoRA 减去基线。像素差越大，画面变化越明显，风格质量需结合盲评判断。</p>
        </template>
        <p v-else class="hint">该任务只生成了一张图，可进行人工评分。使用对照生成即可查看变化指标与热图。</p>
      </section>
      <section class="panel data">
        <h2><ClipboardCheck/>人工评分 <small>{{reviews.length}} 份</small></h2>
        <p class="hint">每份盲评按随机顺序展示图片，隐藏参数与指标。请让评分者直接打开独立链接。</p>
        <div class="actions"><button class="primary" :disabled="busy" @click="begin()"><EyeOff/>开始盲评</button>
          <button class="outline" :disabled="busy" @click="begin(true)"><Copy/>复制链接</button></div>
        <input v-if="link" :value="link" readonly aria-label="独立盲评链接" @click="($event.target as HTMLInputElement).select()">
        <details v-for="(r,i) in reviews" :key="r.id" :open="i===0">
          <summary>{{r.reviewer}} · {{dateText(r.submitted_at)}}</summary>
          <table><thead><tr><th>评分项</th><th v-for="k in r.order" :key="k">{{conditionName(k,rubricOf(job.params),job.result.images[k]?.scale)}}</th></tr></thead>
          <tbody><tr v-for="[key,title] in axes" :key="key"><td>{{title}}</td><td v-for="k in r.order" :key="k">{{r.ratings[k][key]}} / 5</td></tr></tbody></table>
          <p v-if="r.notes" class="hint">{{r.notes}}</p>
        </details>
      </section>
    </div>
  </div>
</template>
