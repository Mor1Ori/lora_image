import { ElMessage } from 'element-plus'
import {ref} from 'vue'

export interface BaseModel {id:string; name:string; available:boolean; ink_available:boolean; background_available:boolean}
export const models=ref<BaseModel[]>([])
export const modelName=(id:string)=>models.value.find(m=>m.id===id)?.name??(id==='rv51'?'Realistic Vision V5.1（已移除）':id)

export type Kind = 'baseline'|'half'|'lora'|'ink'|'background'
export type Mode = 'baseline'|'lora'|'pair'|'triplet'|'styles'|'ghibli_compare'
export type Style = 'ghibli'|'ink'|'background'
export type Rubric = Style|'both'|'compare'
export const styleNames={ghibli:'自训吉卜力', ink:'中国水墨画', background:'第三方吉卜力'}
export interface Params {
  base_model: string
  style: Style
  ink_scale:number
  prompt_policy?:'original'|'style_v1'|'style_v2'
  reference_strength?:number|null
  prompt: string; negative_prompt: string; mode: Mode; seed: number; steps: number;
  guidance_scale: number; lora_scale: number; batch: string
}
export type Metrics = Record<'baseline'|'lora'|'delta',Record<string,number>>
export interface Picture { url: string; seconds: number; peak_cuda_allocated_bytes: number; sha256: string; clip_cosine: number|null; scale:number|null }
export const statusLabels = {
  queued:'排队中',running:'生成中',failed:'失败',succeeded:'已完成',interrupted:'已中断',
}
export interface Job {
  id: string; parent_id: string|null; params: Params; status: keyof typeof statusLabels
  stage: string|null; progress: number; error: string|null; created_at: string; finished_at: string|null
  result: null | {
    model: Record<string,string|number>; images: Partial<Record<Kind,Picture>>;
    metrics: Metrics|null; half_metrics: Metrics|null; ink_metrics: Metrics|null; background_metrics: Metrics|null; clip_model: Record<string,string|number>|null
    clip_error: string|null; metric_version: string|null; mean_abs_pixel_diff:number|null
  }
}
export type Rating = {style:number;ink_style?:number;semantic:number;structure:number;cleanliness:number}
type Axis = [keyof Rating,string,string]
export function reviewAxes(rubric:Rubric='ghibli'):Axis[]{
  const style:Axis[]=[]
  if(rubric!=='ink')style.push(['style',rubric==='both'?'吉卜力贴合度':'风格贴合度','配色、线条和笔触贴合吉卜力画风'])
  if(rubric==='ink'||rubric==='both')style.push([rubric==='both'?'ink_style':'style','水墨贴合度','墨色浓淡、笔触和留白符合中国水墨画特点'])
  return [...style,
  ['semantic','语义准确性','主体、动作与提示词相符'],
  ['structure','结构合理性','比例、空间关系与透视自然'],
  ['cleanliness','画面干净程度','无畸变、重影或局部破碎'],
  ]
}
export function conditionName(kind:Kind,rubric:Rubric,scale?:number|null){
  if(kind==='baseline')return '基线'
  const name=kind==='ink'||rubric==='ink'?'水墨':
    rubric==='compare'&&kind==='lora'?'自训吉卜力':'吉卜力'
  const strength=scale??(kind==='half'?0.5:rubric==='both'?1:null)
  return strength==null?name:name+' · '+(Number.isInteger(strength)?strength.toFixed(1):String(strength))
}
export const rubricOf=(p:Params):Rubric=>p.mode==='styles'?'both':p.mode==='ghibli_compare'?'compare':p.style
export function taskName(p:Params){
  if(isStudioPair(p) && p.style!=='ghibli')return studioStyles[p.style]+' · 基线与 LoRA'
  const name=['ghibli_compare','styles','baseline'].includes(p.mode)?labels[p.mode]:styleNames[p.style]+' · '+labels[p.mode]
  return p.reference_strength==null?name:name+' · 重绘 '+p.reference_strength
}
export interface Review {
  id:string; reviewer:string; submitted_at:string; order:Kind[]; ratings:Record<Kind,Rating>; notes:string
}
export const labels = {baseline:'基线',half:'LoRA 0.5',lora:'LoRA',ink:'水墨',pair:'对照生成',triplet:'三档对照',styles:'多风格对照',ghibli_compare:'吉卜力对照',background:'第三方吉卜力'}
export const studioStyles = {background:'吉卜力',ink:'水墨风'}
export const adapterNames = {background:'GHIBLI_Background',ink:'墨心'}
export const isStudioPair = (p:Params) => p.base_model!=='rv51' && p.mode==='pair' && p.style!=='ghibli' && p.reference_strength==null
export const examples = [
  {id:'bridge',name:'石桥',seed:42,prompt:'An old stone arch bridge over a clear stream with trees on both banks.'},
  {id:'town',name:'小镇',seed:42,prompt:'A small riverside town with tiled roofs at sunset.'},
  {id:'room',name:'卧室',seed:43,prompt:'A small bedroom with morning sunlight falling across a green blanket.'},
]
export function defaults(i=0):Omit<Params,'batch'> {
  return {mode:'pair',base_model:'sd15',style:'background',ink_scale:1,prompt:examples[i].prompt,seed:examples[i].seed,
    negative_prompt:'low quality, blurry, distorted, watermark, text', steps:20,
    guidance_scale:7.5, lora_scale:1}
}
export const pending=(job?:Job|null)=>job?.status==='running'||job?.status==='queued'
export const dateText=(s:string)=>new Date(s).toLocaleString('zh-CN',{
  month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',hour12:false,
})
export const showError=(e:unknown)=>ElMessage.error(e instanceof Error ? e.message : String(e))
export const exportUrl=(id:string)=>'/experiments/'+id+'/export'
export async function api<T>(path:string,body?:unknown):Promise<T>{
  const res=await fetch(path,body!==undefined ? {
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)
  } : {})
  if(!res.ok) {
    const {detail}=await res.json().catch(()=>({}))
    throw new Error(Array.isArray(detail) ? detail.map(x=>x.loc.slice(1).join('.')+' · '+x.msg).join(' / ') :
      detail || '请求失败 ('+res.status+')')
  }
  return res.json()
}
export function navigate(page:string, id=''){
  location.hash='/'+page+(id?'/'+id:'')
}
export async function saveFile(url:string, name:string){
  try {
    const res=await fetch(url)
    if(!res.ok) throw new Error((await res.json()).detail || '下载失败')
    const a=document.createElement('a')
    a.href=URL.createObjectURL(await res.blob()); a.download=name; a.click()
    setTimeout(()=>URL.revokeObjectURL(a.href),30000)
  } catch(e) {showError(e)}
}
export function exportJob(job:Job){
  return saveFile(exportUrl(job.id),'studio-'+job.id+'.zip')
}
