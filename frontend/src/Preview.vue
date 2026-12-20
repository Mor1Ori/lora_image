<script setup lang="ts">
import {ref,computed,watch} from 'vue'
import {ElDialog} from 'element-plus'
import {Columns2,SplitSquareHorizontal,Flame,Download,Maximize2,ChevronsLeftRight,ImageOff} from 'lucide-vue-next'
import {isStudioPair,studioStyles,saveFile,conditionName,rubricOf,type Job,type Kind} from './api'

const props=defineProps<{job:Job}>()
const mode=ref('side'), pos=ref(50), zoom=ref(''), broken=ref(false)
const target=defineModel<'half'|'lora'|'ink'|'background'>('target',{default:'lora'})
const choices=[{key:'side',title:'并排',icon:Columns2},{key:'slide',title:'滑动',icon:SplitSquareHorizontal},{key:'heat',title:'热图',icon:Flame}]
const pictures=computed(()=>{
  const j=props.job
  if(j?.result) return (['baseline','half','lora','ink','background'] as Kind[]).filter(k=>j.result!.images[k]).map(kind=>({
    kind,url:j.result!.images[kind]!.url,
    label:isStudioPair(j.params)&&j.params.style!=='ghibli'
      ? (kind==='baseline'?'Baseline':'LoRA · '+studioStyles[j.params.style]+' × '+j.params.lora_scale)
      : conditionName(kind,rubricOf(j.params),j.result!.images[kind]?.scale??(kind==='half'?0.5:j.params.lora_scale)),
  }))
  return []
})
const compared=computed(()=>pictures.value.find(p=>p.kind===target.value)??pictures.value.at(-1)!)
const heat=computed(()=>'/jobs/'+props.job?.id+'/heatmap?target='+target.value)
watch(()=>props.job.id,()=>{mode.value='side';target.value='lora';pos.value=50;broken.value=false})
function download(url:string,k:string){saveFile(url,(props.job?.id??'sample')+'-'+k+'.png')}
</script>
<template>
  <div class="preview">
    <div class="row preview-head">
      <div class="row gap"><h2>生成结果</h2><span v-if="job" class="done"><i/>已完成</span></div>
      <div class="actions" v-if="pictures.length>1">
      <button v-if="mode==='side'" class="text enlarge" title="放大对照" aria-label="放大对照" @click="zoom='pair'"><Maximize2/></button>
      <div class="segment compact">
        <template v-for="c in choices" :key="c.key">
          <button v-if="job || c.key!=='heat'" :class="{selected:c.key===mode}" @click="mode=c.key;broken=false"><component :is="c.icon"/>{{c.title}}</button>
        </template>
      </div>
      </div>
    </div>
    <div v-if="pictures.length===3 && mode!=='side'" class="target-select">
      与基线对照
      <template v-if="job?.params.mode==='ghibli_compare'">
        <button :aria-pressed="target==='lora'" @click="target='lora'">自训练</button>
        <button :aria-pressed="target==='background'" @click="target='background'">第三方</button>
      </template>
      <template v-else-if="job?.params.mode==='styles'">
        <button :aria-pressed="target==='lora'" @click="target='lora'">吉卜力</button>
        <button :aria-pressed="target==='ink'" @click="target='ink'">中国水墨画</button>
      </template>
      <template v-else>
        <button :aria-pressed="target==='half'" @click="target='half'">LoRA 0.5</button>
        <button :aria-pressed="target==='lora'" @click="target='lora'">LoRA 1.0</button>
      </template>
    </div>
    <div v-if="broken" class="empty"><ImageOff/>图片文件不可用，请重新生成或从历史中选择其他任务。</div>
    <div v-else-if="mode==='side'" class="figures" :class="{one:pictures.length===1,triple:pictures.length===3}">
      <figure v-for="p in pictures" :key="p.url">
        <button class="photo" :aria-label="'放大 '+p.label" @click="zoom=p.url">
          <img :src="p.url" :alt="p.label" @error="broken=true"/>
        </button>
        <figcaption>{{p.label}}</figcaption>
        <div class="pictools">
          <button title="放大查看" @click="zoom=p.url"><Maximize2/></button>
          <button :title="'下载 '+p.label+' 原图'" @click="download(p.url,p.kind)"><Download/></button>
        </div>
      </figure>
    </div>
    <div class="figures one" v-else-if="mode==='slide'">
      <figure class="swipe">
        <img :src="compared.url" alt="LoRA" @error="broken=true"/>
        <img class="above" :style="{clipPath:'inset(0 '+(100-pos)+'% 0 0)'}" :src="pictures[0].url" alt="Baseline" @error="broken=true"/>
        <figcaption>Baseline</figcaption><figcaption class="end">{{compared.label}}</figcaption>
        <span class="handle" :style="{left:pos+'%'}"><ChevronsLeftRight/></span>
        <input type="range" class="split" min="0" max="100" v-model.number="pos" aria-label="对照分界线">
      </figure>
    </div>
    <template v-else>
      <div class="figures one"><figure>
        <button class="photo" @click="zoom=heat"><img :src="heat" alt="差异热图" @error="broken=true"/></button>
        <figcaption>像素差异</figcaption>
        <div class="pictools"><button title="下载差异热图" @click="download(heat,'heatmap-'+target)"><Download/></button></div>
      </figure></div>
      <div class="legend">变化小<span/>变化大</div>
    </template>
    <ElDialog :model-value="!!zoom" @close="zoom=''" title="图片详情" class="zoom" :width="zoom==='pair'?'min(96vw, 1500px)':'min(92vw, 850px)'" align-center destroy-on-close>
      <div class="zoom-pair" :class="{triple:pictures.length===3}" v-if="zoom==='pair'"><figure v-for="p in pictures" :key="p.url"><img :src="p.url" :alt="p.label"><figcaption>{{p.label}}</figcaption></figure></div>
      <img v-else class="detail-photo" :src="zoom" alt="放大预览">
    </ElDialog>
  </div>
</template>
