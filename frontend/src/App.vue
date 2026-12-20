<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { ElDialog } from 'element-plus'
import { PanelsTopLeft, ChartNoAxesColumn, History as Clock, Box, Cpu } from 'lucide-vue-next'
import { api,models,type BaseModel } from './api'
import Studio from './Studio.vue'
import Evaluation from './Evaluation.vue'
import History from './History.vue'
import Blind from './Blind.vue'
import mark from './mark.svg'

const tabs = [
  {key:'studio',title:'生成工作台',icon:PanelsTopLeft},
  {key:'evaluation',title:'对照评测',icon:ChartNoAxesColumn},
  {key:'history',title:'历史记录',icon:Clock},
]
const hash=ref(location.hash)
const parts=computed(()=>hash.value.split('/'))
const section=computed(()=>parts.value[1]||'studio')
const id=computed(()=>parts.value[2]||'')
const online=ref<boolean|null>(null)
const info=ref(false)
function change(){
  hash.value=location.hash; info.value=false
  window.scrollTo(0,0)
}
async function check(){
  try{online.value=(await api<{worker_alive:boolean}>('/health')).worker_alive}
  catch{online.value=false}
  if(section.value!=='blind' && online.value){
    try{models.value=await api<BaseModel[]>('/models')}catch{models.value=[]}
  }
}
const timer=setInterval(check,6000)
onMounted(()=>{check(); window.addEventListener('hashchange',change)})
onUnmounted(()=>{clearInterval(timer);window.removeEventListener('hashchange',change)})
</script>
<template>
  <header class="bar"><div class="shell top">
    <a class="brand" href="#/studio"><img :src="mark" alt="">画境<span>LoRA Studio</span></a>
    <nav v-if="section!=='blind'">
      <a v-for="tab in tabs" :key="tab.key" :href="'#/'+tab.key" :class="{active:section===tab.key}">
        <component :is="tab.icon"/>{{tab.title}}
      </a>
    </nav>
    <div v-if="section!=='blind'" class="tools">
      <div class="online" :class="{offline:!online}"><i/>{{online===null?'连接中':online?'GPU 进程在线':'服务未连接'}}</div>
      <button class="text specs" @click="info=true"><Box/>模型信息</button>
    </div>
    <b v-else class="subtle">匿名评分</b>
  </div></header>
  <main class="shell">
    <div v-if="online===false && section!=='blind'" class="alert">执行进程暂不可用，请检查本地服务。历史记录可在服务恢复后重新加载。</div>
    <Evaluation v-if="section==='evaluation'" :key="hash" :id="id"/>
    <History v-else-if="section==='history'"/>
    <Blind v-else-if="section==='blind'" :key="id" :token="id"/>
    <Studio v-else :id="id" :online="online===true"/>
  </main>
  <ElDialog v-model="info" title="模型信息" width="490px">
    <dl class="details">
      <dt>基础模型</dt><dd><div v-for="m in models" :key="m.id">{{m.name}} · {{m.available?'已安装':'未安装'}}</div></dd>
      <dt>吉卜力</dt><dd>本地训练吉卜力 · Rank 8 · 2000 步<br>lora_image_ghibli_r8_s2000</dd>
      <dt>水墨风</dt><dd>本地训练水墨风 · Rank 8 · 2000 步<br>lora_image_waterink_r8_s2000</dd>
      <dt>采样器</dt><dd>PNDM · 512 × 512</dd>
      <dt>运行模式</dt><dd><Cpu/> 单 GPU · FP16 · 按任务切换底模</dd>
    </dl>
    <p class="hint">每次生成使用的模型版本和权重哈希可在导出文件中查看。</p>
  </ElDialog>
</template>
