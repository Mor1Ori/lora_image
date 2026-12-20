<script setup lang="ts">
import {ref,onMounted,computed} from 'vue'
import {ElMessage} from 'element-plus'
import {Check,ArrowRight} from 'lucide-vue-next'
import {api,reviewAxes,conditionName,navigate,showError,type Rating,type Review,type Rubric} from './api'
const props=defineProps<{token:string}>()
type Session={prompt:string;images:string[];review?:Review;job_id?:string;rubric?:Rubric;ink_scale?:number;lora_scale?:number}
const session=ref<Session>(), ratings=ref<Rating[]>([]),reviewer=ref(''),notes=ref('')
const axes=computed(()=>reviewAxes(session.value?.rubric))
const error=ref(''),busy=ref(false),broken=ref(false)
const complete=computed(()=>ratings.value.length>0&&ratings.value.every(r=>Object.values(r).every(x=>x>0)))
onMounted(async()=>{
  try{
    const s=await api<Session>('/blind/'+props.token)
    session.value=s
    ratings.value=s.images.map((_,i)=>s.review?s.review.ratings[s.review.order[i]]:{
      style:0,semantic:0,structure:0,cleanliness:0,...(s.rubric==='both'?{ink_style:0}:{})
    })
  }catch(e){error.value=(e as Error).message}
})
async function submit(){
  if(!complete.value||!reviewer.value.trim()){ElMessage.warning('请填写匿名编号并完成全部评分');return}
  busy.value=true
  try{
    session.value=await api<Session>('/reviews',{token:props.token,ratings:ratings.value,reviewer:reviewer.value,notes:notes.value})
    window.scrollTo(0,0)
  }catch(e){showError(e)}finally{busy.value=false}
}
</script>
<template>
  <div v-if="!session" class="empty panel">{{error||'读取盲评…'}}</div>
  <div v-else class="blind" :class="{wide:session.images.length===3}">
    <div class="page-title"><h1>{{session.review?'评分已保存':'图像盲评'}}</h1><button v-if="session.review" class="primary" @click="navigate('evaluation',session.job_id)">返回评测<ArrowRight/></button></div>
    <section class="panel data">
      <b>提示词</b>
      <div>{{session.prompt}}</div>
      <div v-if="session.review" class="hint">评分者 {{session.review.reviewer}}　{{session.review.notes}}</div>
      <div v-else class="hint">{{session.rubric==='both'?'每张图分别评两种风格的贴合度，两项得分互不限制。':'请分别为每张图打分。'}}1 分表示明显偏离要求，3 分表示部分满足，5 分表示完全满足。</div>
    </section>
    <div class="blindcards" :class="{single:session.images.length===1,triple:session.images.length===3}">
      <section v-for="(src,i) in session.images" :key="src" class="panel data">
        <h2>图 {{'ABC'[i]}} <span v-if="session.review"> · {{conditionName(session.review.order[i],session.rubric??'ghibli',session.review.order[i]==='ink'?session.ink_scale:session.review.order[i]==='half'?0.5:session.lora_scale??(session.images.length===3?1:null))}}</span></h2>
        <img class="blindpic" :src="src" :alt="'图 '+'ABC'[i]" @error="broken=true">
        <div class="row score" v-for="[key,title,desc] in axes" :key="key">
          <div><b>{{title}}</b><small>{{desc}}</small></div>
          <div class="numbers"><button v-for="n in 5" :key="n" :aria-label="'图'+('ABC'[i])+title+n+'分'" :aria-pressed="ratings[i][key]===n" :disabled="!!session.review" @click="ratings[i][key]=n">{{n}}</button></div>
        </div>
      </section>
    </div>
    <form v-if="!session.review" class="panel data" @submit.prevent="submit">
      <div v-if="broken" class="alert">图片加载失败，请刷新后再评分。</div>
      <div class="review-input"><input placeholder="匿名编号，如 R01" required maxlength="40" v-model="reviewer" aria-label="匿名编号">
        <input placeholder="备注（可选）" maxlength="800" v-model="notes" aria-label="备注">
        <button class="primary" :disabled="busy||broken"><Check/>提交并揭晓</button></div>
    </form>
  </div>
</template>
