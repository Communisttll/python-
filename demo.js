// Browser-only classroom demo. The sample is public. Role rules model the UI,
// not an authentication boundary. No user input is persisted or sent over HTTP.
"use strict";
const demoRequest = (() => {
  let db = structuredClone(compassSample), current = null;
  const passwords = new Map(), avatars = new Map();
  const now = () => new Date().toISOString();
  const need = (ok,message="请检查必填内容、日期或取值范围",status=400) => {
    if(!ok) throw Object.assign(new Error(message),{status});
  };
  const required = v => {const value=String(v??"").trim(); need(value); return value};
  const one = (table,key,id) => db[table].find(x=>x[key]===id);
  const next = (table,key) => 1+Math.max(0,...db[table].map(x=>x[key]));
  const save = (table,key,id,values,unique=[]) => {
    const row=id ? one(table,key,id) : {[key]:next(table,key)};
    need(row,"记录不存在",404);
    for(const fields of unique) need(!db[table].some(x=>x!==row && fields.every(k=>x[k]===values[k])),
        "该编号或关联已存在，请编辑现有记录",409);
    Object.assign(row,values);
    if(!id) db[table].push(row);
    return row;
  };
  const account = id => one("account","account_id",id);
  const name = id => account(id)?.display_name;
  const student = id => one("student","student_id",id);
  const mentor = id => one("mentor","mentor_id",id);
  const tag = id => one("tag","tag_id",id);
  const target = id => one("recommendation_target","target_id",id);
  const policy = () => db.recommendation_policy.find(p=>p.is_active);
  const active = t => t.status==="published" && (!t.deadline || Date.parse(t.deadline)>Date.now());
  const byId = k => (a,b)=>a[k]-b[k];
  const category = t => {
    const {category_name,category_code}=one("tag_category","category_id",t.category_id);
    return {...t,category_name,category_code};
  };
  function catalog(){
    return {courses:db.course, competitions:db.competition, categories:db.tag_category,
      projects:db.research_project.map(p=>({...p,mentor_name:name(mentor(p.mentor_id)?.account_id)??null})),
      mentors:db.mentor.filter(m=>account(m.account_id).status==="active").map(m=>({...m,display_name:name(m.account_id)})),
      tags:db.tag.map(category)};
  }
  const defs = {
    course:["course","course_id","course_name","term","grade"],
    competition:["competition","competition_id","competition_name","member_role","award","participated_on"],
    research:["research_project","project_id","project_title","member_role","contribution","joined_on","left_on"]
  };
  function records(sid){
    return Object.fromEntries(Object.entries(defs).map(([kind,[table,fk,title]])=>{
      const key=kind+"_record_id";
      return [kind,db[kind+"_record"].filter(x=>x.student_id===sid).sort((a,b)=>b[key]-a[key]).map(x=>{
        const source=one(table,fk,x[fk]), extra={course:"credits",competition:"season",research:"research_direction"}[kind];
        return {...x,[title]:source[title],[extra]:source[extra]};
      })];
    }));
  }
  function evidence(e){
    const kind=e.evidence_kind;
    if(kind==="self")return {...e,source_title:"自主提交材料",source_data:{}};
    const [table,fk,title]=defs[kind], key=kind+"_record_id";
    const r=one(kind+"_record",key,e[key]);
    const source_data=kind==="course"?{grade:r.grade,term:r.term}:kind==="competition"?
      {award:r.award,member_role:r.member_role}:{contribution:r.contribution,member_role:r.member_role};
    return {...e,source_title:one(table,fk,r[fk])[title],source_data};
  }
  function submissions(sid){
    return db.student_tag.filter(x=>!sid||x.student_id===sid).map(x=>{
      const {tag_name,category_code,category_name}=category(tag(x.tag_id)), same=e=>e.student_tag_id===x.student_tag_id;
      return {...x,tag_name,category_code,category_name,student_name:name(student(x.student_id).account_id),
        evidence:db.tag_evidence.filter(same).map(evidence),
        reviews:db.tag_review.filter(same).reverse().map(r=>({...r,reviewer_name:name(r.reviewer_id)}))};
    }).sort((a,b)=>(b.review_status==="pending")-(a.review_status==="pending")||Date.parse(b.submitted_at)-Date.parse(a.submitted_at));
  }
  function portrait(sid,details=true){
    const {account_id,...s}=student(sid), r=records(sid);
    const approved_tags=submissions(sid).filter(t=>t.review_status==="approved").sort(byId("tag_id")).map(t=>{
      const {tag_id,tag_name,level}=t;
      const info={tag_id,tag_name,level,category:t.category_code,tag_code:tag(tag_id).tag_code};
      if(details) info.evidence=t.evidence.map(({evidence_id,evidence_kind,description,course_record_id,competition_record_id,research_record_id})=>
        ({evidence_id,kind:evidence_kind,description,course_record_id,competition_record_id,research_record_id}));
      else info.evidence_count=t.evidence.length;
      return info;
    });
    const interests=db.student_interest.filter(x=>x.student_id===sid).sort(byId("tag_id")).map(({tag_id,priority})=>({tag_id,priority,tag_name:tag(tag_id).tag_name}));
    return {...s,display_name:name(account_id),course_count:r.course.length,competition_count:r.competition.length,
      research_count:r.research.length,approved_tags,interests};
  }
  function requirements(id){
    return db.target_requirement.filter(r=>r.target_id===id).map(({tag_id,importance,required_level})=>
      ({tag_id,importance,required_level,tag_name:tag(tag_id).tag_name})).sort((a,b)=>b.importance-a.importance||a.tag_id-b.tag_id);
  }
  const rounded = n=>Math.round(n*100+1e-8)/100;
  const ranked = (a,b)=>b.total_score-a.total_score || a.target_id-b.target_id;
  // Same two-stage rounding, caps and tie breaking as fn_score_profile.
  function score(profile){
    const {ability_weight,interest_weight,version_code}=policy(), results=[];
    for(const t of db.recommendation_target.filter(active)){
      const {target_id,headline,summary,target_kind,deadline}=t;
      let ability=0,interest=0,total=0;
      const parts=requirements(target_id).map(r=>{
        const a=profile.approved_tags.find(x=>x.tag_id===r.tag_id);
        const student_level=a?.level||0, interest_priority=profile.interests.find(x=>x.tag_id===r.tag_id)?.priority||0;
        total+=r.importance;
        ability+=r.importance*Math.min(student_level/r.required_level,1);
        interest+=r.importance*interest_priority/5;
        return {...r,student_level,interest_priority,gap:Math.max(0,r.required_level-student_level),evidence:a?.evidence||[]};
      });
      if(!total) continue;
      const ability_score=rounded(100*ability/total),interest_score=rounded(100*interest/total);
      results.push({target_id,ability_score,interest_score,total_score:rounded(ability_score*ability_weight+interest_score*interest_weight),
        explanation_data:{headline,summary,target_kind,deadline,ability_weight,interest_weight,policy_version:version_code,requirements:parts}});
    }
    return results.sort(ranked);
  }
  function simulate(sid,data){
    const p=portrait(sid), before=score(p), changes=[];
    const tags=submissions(sid).map(({tag_id,level,review_status})=>({tag_id,level,review_status})).sort(byId("tag_id"));
    const basis=JSON.stringify([policy().policy_id,before,tags]), updated=!!data.basis&&data.basis!==basis;
    for(const [key,val] of Object.entries(updated?{}:data.overrides||{})){
      const tag_id=+key, level=+val;
      need(tag(tag_id)&&Number.isInteger(level)&&level>=0&&level<=5);
      const old=p.approved_tags.find(t=>t.tag_id===tag_id), base=old?.level||0;
      if(base===level)continue;
      changes.push({tag_id,tag_name:tag(tag_id).tag_name,before:base,after:level});
      if(old)Object.assign(old,{level,evidence:[]});else p.approved_tags.push({tag_id,level,evidence:[]});
    }
    const items=score(p).map((x,i)=>{
      const j=before.findIndex(b=>b.target_id===x.target_id), previous=before[j];
      return {...x,before_score:previous.total_score,before_rank:j+1,after_rank:i+1,before_ability:previous.ability_score,delta:rounded(x.total_score-previous.total_score)};
    });
    return {items,changes,policy:policy(),basis,updated,submissions:tags};
  }
  const snapshots=sid=>db.profile_snapshot.filter(x=>x.student_id===sid).map(x=>({...x,run_id:one("recommendation_run","snapshot_id",x.snapshot_id)?.run_id})).sort((a,b)=>b.version_no-a.version_no);
  function generate(sid){
    const p=portrait(sid), rows=records(sid);
    const snapshot_data={...p,catalog_size:db.tag.length,axis_version:1};
    for(const [key,kind] of Object.entries({courses:"course",competitions:"competition",research:"research"})){
      snapshot_data[key]=rows[kind].reverse().map(({student_id,recorded_at,[kind+"_record_id"]:record_id,...rest})=>({...rest,record_id}));
    }
    const {snapshot_id}=save("profile_snapshot","snapshot_id",0,{student_id:sid,created_at:now(),version_no:(snapshots(sid)[0]?.version_no||0)+1,snapshot_data});
    const {run_id}=save("recommendation_run","run_id",0,{snapshot_id,policy_id:policy().policy_id,generated_at:now()});
    for(const item of score(p))save("recommendation_item","item_id",0,{...item,run_id});
    return run_id;
  }
  function recommendations(sid,id){
    const history=snapshots(sid), snap=id?history.find(s=>s.run_id===id):history[0];
    if(!snap&&!id)return {run:null,items:[]};
    need(snap,"推荐记录不存在",404);
    const {student_id,version_no,created_at,run_id}=snap, r=one("recommendation_run","run_id",run_id);
    const run={...r,student_id,version_no,created_at,version_code:one("recommendation_policy","policy_id",r.policy_id).version_code};
    const items=db.recommendation_item.filter(i=>i.run_id===run_id).sort(ranked).map((i,n)=>{
      const t=target(i.target_id);
      return {...i,student_id,version_no,rank_no:n+1,summary:i.explanation_data.summary,target_status:t.status,available:active(t),
        attitude:db.recommendation_feedback.findLast(f=>f.item_id===i.item_id&&f.action!=="click")?.action??null};
    });
    return {run,items};
  }
  function feedback(){
    return db.recommendation_feedback.map(f=>{
      const item=one("recommendation_item","item_id",f.item_id), run=one("recommendation_run","run_id",item.run_id);
      const sid=one("profile_snapshot","snapshot_id",run.snapshot_id).student_id;
      const {headline,target_kind}=item.explanation_data;
      return {...f,student_id:sid,target_id:item.target_id,student_name:name(student(sid).account_id),headline,target_kind};
    }).reverse();
  }
  function targets(owner){
    const log=feedback();
    return db.recommendation_target.filter(t=>!owner||owner===t.publisher_id).map(t=>{
      let clicks=0;
      const latest=new Map();
      for(const f of log.filter(x=>x.target_id===t.target_id)){
        if(f.action==="click")clicks++;
        else if(!latest.has(f.student_id))latest.set(f.student_id,f.action);
      }
      const count=action=>[...latest.values()].filter(x=>x===action).length;
      return {...t,publisher_name:name(t.publisher_id),requirements:requirements(t.target_id),clicks,
        interested:count("interested"),not_interested:count("not_interested")};
    });
  }
  function authorized(mid){
    return db.student.flatMap(s=>{
      const grants=db.privacy_grant.filter(g=>g.mentor_id===mid&&g.student_id===s.student_id&&!g.revoked_at&&(!g.expires_at||Date.parse(g.expires_at)>Date.now()));
      const scopes=grants.map(g=>g.scope).sort();
      return !scopes.length?[]:[{student_id:s.student_id,scopes,display_name:scopes.includes("profile")?name(s.account_id):null,
        expires:Object.fromEntries(grants.map(g=>[g.scope,g.expires_at]))}];
    });
  }
  function workspace(user,profile){
    const common={user,catalog:catalog()};
    if(user.role==="student"){
      const sid=profile.student_id;
      const grants=db.privacy_grant.filter(g=>g.student_id===sid).map(g=>({...g,mentor_name:name(mentor(g.mentor_id).account_id)}));
      return {...common,portrait:portrait(sid),records:records(sid),tags:submissions(sid),grants,snapshots:snapshots(sid),
        recommendations:recommendations(sid),policy:policy()};
    }
    if(user.role==="mentor")return {...common,targets:targets(current),students:authorized(profile.mentor_id),profile};
    const reviews=submissions();
    return {...common,targets:targets(),reviews,counts:{students:db.student.length,mentors:db.mentor.length,
      pending:reviews.filter(r=>r.review_status==="pending").length,runs:db.recommendation_run.length,
      clicks:db.recommendation_feedback.filter(f=>f.action==="click").length},
      policies:db.recommendation_policy.slice().reverse(),portraits:db.student.map(s=>portrait(s.student_id,false)),
      accounts:db.account.map(a=>({...a,student_no:one("student","account_id",a.account_id)?.student_no??null,
        staff_no:one("mentor","account_id",a.account_id)?.staff_no??null})),feedback:feedback().slice(0,60)};
  }
  const rating=n=>Number.isInteger(+n)&&+n>=1&&+n<=5;
  function studentAction(sid,action,key,suffix,method,data,query){
    const id=+key, ok={ok:true};
    if(action==="profile"){student(sid).bio=String(data.bio||"").trim();return ok}
    if(action==="records"){
      const k=key, table=k+"_record", pk=table+"_id", rid=+suffix||0;
      need(Object.hasOwn(defs,k));
      const [ref,fk,title,...fields]=defs[k];
      if(rid)need(one(table,pk,rid)?.student_id===sid,"经历不存在",404);
      const linked=db.tag_evidence.filter(e=>e[pk]===rid);
      if(method==="DELETE"){
        need(!linked.length,"该经历仍被能力证据引用，请先调整相关材料",409);
        db[table]=db[table].filter(r=>r[pk]!==rid);
        return ok;
      }
      const values={student_id:sid,[fk]:+data[fk]};
      need(one(ref,fk,values[fk]));
      for(const f of fields)values[f]=f==="left_on"?data[f]||null:required(data[f]);
      if(k==="course"){
        values.grade=+values.grade;
        need(values.grade>=0&&values.grade<=100&&values.term.length<=24,"成绩应在 0—100 之间，学期最多 24 个字符");
        if(!rid)values.recorded_at=now();
      }
      need(!values.left_on||values.left_on>=values.joined_on);
      const record=save(table,pk,rid,values,[["student_id",fk,...(k==="course"?["term"]:[])]]);
      for(const e of linked)Object.assign(one("student_tag","student_tag_id",e.student_tag_id),{review_status:"pending",submitted_at:now()});
      return {...ok,record_id:record[pk]};
    }
    if(action==="tags"){
      need(tag(id)&&rating(data.level)&&data.evidence?.length,"请至少提交一条有效证据");
      const old=db.student_tag.find(t=>t.tag_id===id&&t.student_id===sid);
      const {student_tag_id}=save("student_tag","student_tag_id",old?.student_tag_id,{tag_id:id,student_id:sid,level:+data.level,review_status:"pending",submitted_at:now()});
      db.tag_evidence=db.tag_evidence.filter(e=>e.student_tag_id!==student_tag_id);
      for(const e of data.evidence){
        const k=e.kind||"self", fk=k+"_record_id";
        const values={student_tag_id,evidence_kind:k,description:required(e.description),submitted_at:now(),
          course_record_id:null,competition_record_id:null,research_record_id:null};
        if(k!=="self"){
          need(Object.hasOwn(defs,k)&&one(k+"_record",fk,+e.source_id)?.student_id===sid,"请选择自己的经历作为证据");
          values[fk]=+e.source_id;
        }
        save("tag_evidence","evidence_id",0,values);
      }
      return {...ok,student_tag_id};
    }
    if(action==="interests"){
      db.student_interest=db.student_interest.filter(t=>t.student_id!==sid);
      for(const x of data.interests){
        need(tag(+x.tag_id)&&rating(x.priority));
        save("student_interest","interest_id",0,{student_id:sid,tag_id:+x.tag_id,priority:+x.priority,created_at:now()},[["student_id","tag_id"]]);
      }
      return ok;
    }
    if(action==="recommendations")return recommendations(sid,method==="POST"?generate(sid):+query.get("run_id"));
    if(action==="simulate")return simulate(sid,data);
    if(action==="feedback"){
      const item=one("recommendation_item","item_id",+data.item_id);
      need(item&&snapshots(sid).some(s=>s.run_id===item.run_id)&&["click","interested","not_interested"].includes(data.action));
      save("recommendation_feedback","feedback_id",0,{item_id:item.item_id,action:data.action,reason:data.reason||null,occurred_at:now()});
      return ok;
    }
    if(action==="grants"){
      const expiry=data.expires_at?new Date(data.expires_at).toISOString():null;
      need(mentor(id)&&(!expiry||Date.parse(expiry)>Date.now()),"到期时间应晚于现在");
      for(const scope of ["profile","course","competition","research"]){
        const g=db.privacy_grant.find(x=>x.student_id===sid&&x.mentor_id===id&&x.scope===scope);
        if(data.scopes.includes(scope))save("privacy_grant","grant_id",g?.grant_id,{student_id:sid,mentor_id:id,scope,granted_at:now(),expires_at:expiry,revoked_at:null});
        else if(g&&!g.revoked_at)g.revoked_at=now();
      }
      return ok;
    }
    need(false,"操作不存在",404);
  }
  function manage(type,id,close,d,mid){
    if(type==="projects"){
      if(mid&&id)need(one("research_project","project_id",id)?.mentor_id===mid,"只能编辑自己的课题",403);
      const mentor_id=mid||+d.mentor_id||null;
      need(!mentor_id||mentor(mentor_id));
      need(!d.ends_on||d.starts_on<=d.ends_on);
      need(["planned","ongoing","completed"].includes(d.status));
      const {project_id}=save("research_project","project_id",id,{mentor_id,project_title:required(d.project_title),
        research_direction:required(d.research_direction),summary:required(d.summary),starts_on:required(d.starts_on),ends_on:d.ends_on||null,status:d.status});
      return {ok:true,project_id};
    }
    if(id)need(target(id)&&(!mid||target(id).publisher_id===current),"只能管理自己发布的机会",403);
    if(close){target(id).status="closed";return {ok:true}}
    const {target_kind,status}=d, source=+d.source_id, fk=target_kind+"_id";
    need(["mentor","competition","project"].includes(target_kind)&&["published","draft","closed"].includes(status));
    const ref=one(target_kind==="project"?"research_project":target_kind,fk,source);
    need(ref&&(!mid||target_kind==="competition"||ref.mentor_id===mid),"请选择有权发布的关联对象");
    const req=d.requirements||[];
    need(status!=="published"||req.length,"发布前请至少配置一项标签要求");
    const {target_id}=save("recommendation_target","target_id",id,{target_kind,status,headline:required(d.headline),
      summary:required(d.summary),deadline:d.deadline?new Date(d.deadline).toISOString():null,
      mentor_id:null,competition_id:null,project_id:null,[fk]:source,...(id?{}:{publisher_id:current,created_at:now()})},[[fk]]);
    db.target_requirement=db.target_requirement.filter(r=>r.target_id!==target_id);
    for(const r of req){
      need(tag(+r.tag_id)&&rating(r.importance)&&rating(r.required_level));
      save("target_requirement","requirement_id",0,{target_id,tag_id:+r.tag_id,importance:+r.importance,required_level:+r.required_level},[["target_id","tag_id"]]);
    }
    return {ok:true,target_id};
  }
  function updateProfile(profile,role,d){
    const bio=String(d.bio||"").trim();
    need(bio.length<=300,"个人介绍请控制在 300 个字以内");
    if(role==="student"){
      const student_no=required(d.student_no),cohort=+d.cohort;
      need(student_no.length<=32&&Number.isInteger(cohort)&&cohort>=1950&&cohort<=2100);
      save("student","student_id",profile?.student_id,{student_no,cohort,bio,major:required(d.major),account_id:profile.account_id},[["student_no"]]);
    }
    if(role==="mentor"){
      const staff_no=required(d.staff_no);
      save("mentor","mentor_id",profile?.mentor_id,{staff_no,department:required(d.department),title:required(d.title||"导师"),bio,account_id:profile.account_id},[["staff_no"]]);
    }
  }
  function adminAction(action,key,suffix,d){
    const id=+key, ok={ok:true};
    if(action==="reviews"){
      const row=one("student_tag","student_tag_id",id);
      need(row?.review_status==="pending","这条申报已处理，请刷新后查看");
      need(["approved","rejected"].includes(d.decision));
      save("tag_review","review_id",0,{student_tag_id:id,reviewer_id:current,decision:d.decision,comment:required(d.comment),reviewed_at:now()});
      row.review_status=d.decision;
      return ok;
    }
    if(action==="policies"){
      const a=+d.ability_weight;
      need(a>=0&&a<=1);
      policy().is_active=false;
      const {policy_id}=save("recommendation_policy","policy_id",0,{version_code:required(d.version_code),policy_name:required(d.policy_name),
        ability_weight:a,interest_weight:+(1-a).toFixed(8),is_active:true,created_at:now()},[["version_code"]]);
      return {...ok,policy_id};
    }
    if(action==="tags"){
      need(one("tag_category","category_id",+d.category_id));
      const {tag_id}=save("tag","tag_id",id,{tag_code:required(d.tag_code),tag_name:required(d.tag_name),
        description:required(d.description),category_id:+d.category_id},[["tag_code"],["category_id","tag_name"]]);
      return {...ok,tag_id};
    }
    if(action==="catalog"){
      if(key==="course"){
        need(+d.credits>0,"学分必须大于 0");
        const row=save(key,"course_id",+suffix,{course_code:required(d.course_code),course_name:required(d.course_name),credits:+d.credits},[["course_code"]]);
        return {...ok,item_id:row.course_id};
      }
      need(key==="competition");
      const row=save(key,"competition_id",+suffix,{competition_name:required(d.competition_name),competition_level:required(d.competition_level),
        season:required(d.season),organizer:required(d.organizer)},[["competition_name","season"]]);
      return {...ok,item_id:row.competition_id};
    }
    if(action==="accounts"){
      if(id){
        need(account(id)&&account(id).role!=="admin"&&["active","disabled"].includes(d.status));
        account(id).status=d.status;
        return ok;
      }
      const role=d.role, login_name=required(d.login_name);
      need(["student","mentor"].includes(role)&&required(d.password).length>=8);
      need(/^[a-zA-Z0-9_.@-]{1,64}$/.test(login_name),"登录名请使用字母、数字、点、下划线、@ 或短横线");
      const {account_id}=save("account","account_id",0,{role,login_name,display_name:required(d.display_name),status:"active",created_at:now()},[["login_name"]]);
      updateProfile({account_id},role,d);
      passwords.set(account_id,d.password);
      return {...ok,account_id};
    }
    need(false,"操作不存在",404);
  }
  function dispatch(path,method,d){
    const url=new URL(path,"https://demo.invalid");
    const [,,area,action,key,suffix]=url.pathname.split("/");
    if(area==="logout"){current=null;return {ok:true}}
    if(area==="login"){
      const user=one("account","login_name",d.login_name);
      need(user?.status==="active"&&d.password===(passwords.get(user.account_id)??"DemoOnly!"),"账号或密码不正确，或账户已停用",401);
      current=user.account_id;
      return {user};
    }
    const user=account(current);
    need(user?.status==="active","请先登录",401);
    const role=user.role, profile=role==="admin"?null:one(role,"account_id",current);
    if(area==="me")return user;
    if(area==="account"){
      if(action==="avatar"){
        const value=String(d.data_url);
        need(/^data:image\/(png|jpeg|webp);base64,[A-Za-z0-9+/=]+$/.test(value)&&value.length<=2000100,"请选择不超过 1.5MB 的 PNG、JPG 或 WebP 照片");
        avatars.set(current,value);
        return {ok:true,avatar_url:value};
      }
      if(method==="PUT"){
        const display_name=required(d.display_name);
        need(display_name.length<=80);
        updateProfile(profile,role,d);
        user.display_name=display_name;
      }
      return {...user,avatar_url:avatars.get(current)||null,profile};
    }
    if(["projects","targets"].includes(area)&&role!=="student")return manage(area,+action,key==="close",d,profile?.mentor_id);
    need(area===role,"当前角色无权执行此操作",403);
    if(action==="workspace")return workspace(user,profile);
    if(role==="student")return studentAction(profile.student_id,action,key,suffix,method,d,url.searchParams);
    if(role==="admin")return adminAction(action,key,suffix,d);
    if(action==="profile"){updateProfile(profile,role,{...profile,...d});return {ok:true}}
    if(action==="students"){
      const sid=+key, allowed=authorized(profile.mentor_id).find(s=>s.student_id===sid);
      need(allowed,"该学生尚未向你授权，或授权已撤销/到期",404);
      const scopes=allowed.scopes;
      return {student_id:sid,scopes,...(scopes.includes("profile")?{profile:portrait(sid,false)}:{}),
        records:Object.fromEntries(Object.entries(records(sid)).filter(([k])=>scopes.includes(k)))};
    }
    need(false,"操作不存在",404);
  }
  return async (path,options={})=>{
    const method=options.method||"GET";
    const previous=db;
    if(method!=="GET"&&!path.endsWith("/simulate")) db=structuredClone(db);
    try {
      const result=dispatch(path,method,JSON.parse(options.body||"{}"));
      return new Response(JSON.stringify(result));
    }catch(error){
      db=previous;
      if(!error.status) console.error(error);
      return new Response(JSON.stringify({error:error.status?error.message:"请检查表单内容"}),{status:error.status||400});
    }
  };
})();

