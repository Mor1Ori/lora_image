<script setup lang="ts">
import {ref, reactive, computed, watch, onUnmounted, nextTick} from 'vue'
import {ElSlider,ElMessage} from 'element-plus'
import {SlidersHorizontal, RotateCcw, Dice5, Sparkles, ChevronDown, ChevronRight, Download,
  ArrowRight, ArrowUpRight, Timer, Scan, Cpu, History, LoaderCircle, CircleAlert, Minus, Plus, Layers3, Box} from 'lucide-vue-next'
import {api, defaults, examples, exportJob, type Job, navigate, pending, showError, statusLabels, dateText} from './api'
import Preview from './Preview.vue'
import {models,modelName,taskName,isStudioPair,adapterNames,studioStyles} from './api'
const props=defineProps<{id:string;online:boolean}>()
const form=reactive(defaults())
const inkReady=computed(()=>models.value.some(m=>m.id===form.base_model&&m.ink_available))
const bgReady=computed(()=>models.value.some(m=>m.id===form.base_model&&m.background_available))
const styleKey=computed(()=>form.style==='ink'?'ink':'background')
const ready=computed(()=>models.value.some(m=>m.id===form.base_model&&m.available)&&(styleKey.value==='ink'?inkReady.value:bgReady.value))
const selected=ref<Job|null>(null), recent=ref<Job[]>([])
const extra=ref(false), sending=ref(false), loading=ref(true), error=ref('')
const stage:Record<string,string>={background:'生成第三方吉卜力图',ink:'生成中国水墨画',loading:'加载模型',baseline:'生成基线图',half:'生成半强度图',clip:'计算 CLIP 图文相似度',lora:'生成 LoRA 风格图',saving:'保存图片'}
const stats=computed(()=>{
  const images=Object.values(selected.value?.result?.images||{})
  return {seconds:images.reduce((s,v)=>s+v.seconds,0),memory:Math.max(0,...images.map(v=>v.peak_cuda_allocated_bytes))/1024**3}
})
let generation=0
let timer:number
function choose(job:Job|null){
  selected.value=job
  if(job) {
    const {reference_strength,prompt_policy,batch,...p}=job.params
    Object.assign(form,p,{
      base_model:p.base_model==='rv51'?'storybook':p.base_model,
      mode:'pair',style:p.style==='ink'?'ink':'background',ink_scale:1,
      lora_scale:p.lora_scale||1,
    })
    extra.value=false
    if(job.status==='succeeded') localStorage.setItem('studio:last',job.id)
  }
}
async function refresh(first=false){
  const token=generation
  try{
    const rows=(await api<Job[]>('/jobs?limit=20')).filter(j=>isStudioPair(j.params)).slice(0,6)
    const current=props.id ? (rows.find(j=>j.id===props.id)??await api<Job>('/jobs/'+props.id)) : rows[0]
    if(token!==generation)return
    recent.value=rows
    if(first || current?.id!==selected.value?.id) choose(current||null)
    else selected.value=current||null
    if(current?.status==='succeeded')localStorage.setItem('studio:last',current.id)
    error.value=''
    if(first && current && props.id && matchMedia('(max-width:780px)').matches){
      await nextTick()
      document.querySelector('.output')?.scrollIntoView({block:'start'})
    }
  }catch(e){ if(token===generation)error.value=(e as Error).message }
  finally{
    if(token===generation){
      loading.value=false
      if(error.value||pending(selected.value)||recent.value.some(pending))
        timer=window.setTimeout(()=>refresh(!!error.value),error.value?4000:950)
    }
  }
}
watch(()=>props.id,()=>{generation++;clearTimeout(timer);loading.value=true;refresh(true)},{immediate:true})
onUnmounted(()=>{generation++;clearTimeout(timer)})
function example(i:number){
  form.prompt=examples[i].prompt
  form.seed=examples[i].seed
}
function reset(){Object.assign(form,defaults());extra.value=false}
async function submit(retry=false){
  if(sending.value||!props.online||(!retry&&!ready.value))return
  if(!retry&&!form.prompt.trim()){ElMessage.warning('请输入提示词');return}
  sending.value=true
  try{
    const job=retry && selected.value
      ? await api<Job>('/jobs/'+selected.value.id+'/retry',{})
      : await api<Job>('/jobs',{...form,mode:'pair',style:styleKey.value})
    navigate('studio',job.id)
  } catch(e){ showError(e) }
  finally{sending.value=false}
}
function randomize(){form.seed=crypto.getRandomValues(new Uint32Array(1))[0]}
</script>
<template>
  <div class="workspace">
    <form class="panel settings" @submit.prevent="submit()">
      <div class="row"><h2><SlidersHorizontal/>生成设置</h2><button type="button" class="text quiet" @click="reset"><RotateCcw/>重置</button></div>
      <div class="model">
        <label class="model-label" for="base-model"><Box/>底模</label>
        <select id="base-model" v-model="form.base_model">
          <option v-for="m in models" :key="m.id" :value="m.id" :disabled="!m.available">{{m.name}}{{m.available?'':' · 未安装'}}</option>
        </select>
        <label class="model-label" for="style"><Layers3/>风格</label>
        <select id="style" v-model="form.style">
          <option v-for="(name,key) in studioStyles" :key="key" :value="key" :disabled="key==='ink'?!inkReady:!bgReady">{{name}}</option>
        </select>
        <small v-if="!models.length">正在读取本机底模…</small>
        <small v-else-if="!ready">请检查底模和 {{adapterNames[styleKey]}} 是否已安装</small>
      </div>
      <div>
        <div class="row fieldlabel"><label for="prompt">正向提示词</label>
          <div class="presets"><button type="button" v-for="(e,i) in examples" :key="e.id" :class="{chosen:form.prompt===e.prompt}" @click="example(i)">{{e.name}}</button></div>
        </div>
        <div class="prompt-wrap"><textarea id="prompt" v-model="form.prompt" placeholder="用英文描述想生成的画面…" required maxlength="500" rows="4"/><small>{{form.prompt.length}} / 500</small></div>
      </div>
      <div class="two">
        <div><label class="fieldlabel" for="seed">随机种子</label><div class="group"><input id="seed" type="number" required min="0" max="4294967295" v-model.number="form.seed"><button type="button" title="随机种子" @click="randomize"><Dice5/></button></div></div>
        <div><label class="fieldlabel" for="steps">推理步数</label><div class="group number">
          <button type="button" aria-label="减少步数" @click="form.steps=Math.max(2,form.steps-1)"><Minus/></button>
          <input id="steps" type="number" required min="2" max="100" v-model.number="form.steps">
          <button type="button" aria-label="增加步数" @click="form.steps=Math.min(100,Number(form.steps)+1)"><Plus/></button>
        </div></div>
      </div>
      <div class="slider">
        <div class="row"><label for="guidance">提示词引导强度 <span>CFG</span></label><input type="number" id="guidance" required min="1" max="20" step="any" v-model.number="form.guidance_scale"></div>
        <ElSlider v-model="form.guidance_scale" :min="1" :max="20" :step="0.1" aria-label="引导强度"/>
      </div>
      <div class="slider">
        <div class="row"><label for="scale">LoRA 强度</label><input type="number" id="scale" required min="0.01" max="1.5" step="any" v-model.number="form.lora_scale"></div>
        <ElSlider v-model="form.lora_scale" :min="0.01" :max="1.5" :step="0.01" aria-label="风格强度"/>
      </div>
      <button type="button" class="row advanced" :aria-expanded="extra" @click="extra=!extra">更多设置 <span>负向提示词</span><ChevronDown :class="{rotate:extra}"/></button>
      <template v-if="extra">
        <div><label class="fieldlabel" for="negative">负向提示词</label><textarea id="negative" v-model="form.negative_prompt" maxlength="500" rows="2"/></div>
      </template>
      <button class="primary submit" :disabled="!online||!ready||sending"><Sparkles/>{{sending?'正在提交':pending(selected)?'加入生成队列':'生成对照图'}}</button>
    </form>
    <div class="results">
      <section class="panel output">
        <div v-if="error" class="empty"><CircleAlert/>{{error}}<button class="outline" @click="navigate('studio')">回到工作台</button></div>
        <div v-else-if="loading" class="empty"><LoaderCircle class="spin"/>读取任务…</div>
        <div v-else-if="selected && pending(selected)" class="empty">
          <LoaderCircle class="spin"/><h2>{{selected.status==='queued'?'等待 GPU 空闲':stage[selected.stage||'']||'生成中'}} · {{selected.progress}}%</h2>
          <progress :value="selected.progress" max="100"/><span>{{selected.params.prompt}}</span>
          <button class="text" @click="navigate('history')">查看队列<ArrowRight/></button>
        </div>
        <div v-else-if="selected && !selected.result" class="empty"><CircleAlert/>
          <h2>任务{{statusLabels[selected.status]}}</h2>{{selected.error}}
          <button v-if="isStudioPair(selected.params)" class="outline" :disabled="!online||sending" @click="submit(true)">按原参数重试</button>
        </div>
        <div v-else-if="!selected" class="empty"><Layers3/><h2>基线与 LoRA 对照</h2>选择底模和风格，点击「生成对照图」查看结果。</div>
        <template v-else>
          <div class="output-model"><Box/>{{modelName(selected?.params.base_model??'sd15')}}<small v-if="form.base_model!==(selected?.params.base_model??'sd15')">下次生成使用 {{modelName(form.base_model)}}</small></div>
          <p v-if="!isStudioPair(selected.params)" class="hint">历史记录 · {{taskName(selected.params)}}。新任务将按左侧设置独立文生图。</p>
          <Preview :job="selected"/>
          <p v-if="selected.params.reference_strength" class="reference-info">第三方 LoRA · {{adapterNames[selected.params.style==='ink'?'ink':'background']}} · 基线图重绘 {{selected.params.reference_strength}} · {{selected.result?.model.redraw_steps}} 步</p>
          <div v-if="selected?.result" class="summary">
            <div class="meta"><span><Scan/>512 × 512</span><span title="生成耗时合计"><Timer/>{{stats.seconds.toFixed(2)}} s</span><span title="峰值显存"><Cpu/>{{stats.memory.toFixed(2)}} GiB</span></div>
            <div class="actions">
              <button class="outline" @click="exportJob(selected)"><Download/>导出</button>
              <button class="primary" @click="navigate('evaluation',selected.id)">进入评测<ArrowRight/></button>
            </div>
          </div>
        </template>
      </section>
      <section class="panel recents">
        <div class="row"><h3><History/>最近生成</h3><button class="text quiet" @click="navigate('history')">全部记录<ArrowUpRight/></button></div>
        <div v-if="!recent.length" class="hint">生成的图片会自动保存在本机，可随时从这里打开。</div>
        <div v-else class="recent-list">
          <button v-for="job in recent" :key="job.id" :class="{current:selected?.id===job.id}" @click="navigate('studio',job.id)" :title="job.params.prompt">
            <img v-if="job.result" :src="(job.result.images.lora??job.result.images.baseline)?.url" alt="">
            <LoaderCircle v-else-if="pending(job)" class="spin"/><CircleAlert v-else/>
            <div><b>{{job.result?taskName(job.params):statusLabels[job.status]}}</b><small>{{dateText(job.created_at)}}</small></div>
            <ChevronRight/>
          </button>
        </div>
      </section>
    </div>
  </div>
</template>
