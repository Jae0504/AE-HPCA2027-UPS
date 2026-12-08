#pragma once
// Graph traversal copied from final_experiment_v2.cpp search_ol; only engine type/name generalized.
template <class Engine>
std::vector<std::pair<float, hnswlib::labeltype>> search_predicate(
    const hnswlib::HierarchicalNSW<float>& idx, const float* q,
    size_t k, size_t ef, Engine& eng) {
    std::vector<std::pair<float, hnswlib::labeltype>> result;
    hnswlib::tableint cur = idx.enterpoint_node_;
    float curd = idx.fstdistfunc_(q, idx.getDataByInternalId(cur), idx.dist_func_param_);
    for (int lv = idx.maxlevel_; lv > 0; --lv) {
        bool changed = true;
        while (changed) { changed = false;
            auto* d = reinterpret_cast<unsigned int*>(idx.get_linklist(cur, lv));
            int sz = idx.getListCount(d); auto* dl = reinterpret_cast<hnswlib::tableint*>(d+1);
            for (int i=0;i<sz;++i) { float dd = idx.fstdistfunc_(q,idx.getDataByInternalId(dl[i]),idx.dist_func_param_);
                if (dd<curd){curd=dd;cur=dl[i];changed=true;} } } }
    auto* vl = idx.visited_list_pool_->getFreeVisitedList();
    auto* vis = vl->mass; auto tag = vl->curV;
    CQ<float> top, cands;
    cands.emplace(-idx.fstdistfunc_(q,idx.getDataByInternalId(cur),idx.dist_func_param_), cur);
    vis[cur]=tag; float lb=std::numeric_limits<float>::max();
    while (!cands.empty()) {
        auto [nd,nid]=cands.top(); float cd=-nd;
        if (cd>lb && top.size()>=ef) break; cands.pop();
        int* data=reinterpret_cast<int*>(idx.get_linklist0(nid));
        size_t sz=idx.getListCount(reinterpret_cast<hnswlib::linklistsizeint*>(data));
        for (size_t j=1;j<=sz;++j) {
            auto cid=static_cast<hnswlib::tableint>(*(data+j));
            if (vis[cid]==tag) continue; vis[cid]=tag;
            if (!eng.allow_traversal(cid)) continue;
            float dist=idx.fstdistfunc_(q,idx.getDataByInternalId(cid),idx.dist_func_param_);
            if (top.size()<ef||lb>dist) {
                cands.emplace(-dist,cid);
                if (!idx.isMarkedDeleted(cid)&&eng.allow_result(cid)) top.emplace(dist,cid);
                while(top.size()>ef) top.pop();
                if(!top.empty()) lb=top.top().first; } } }
    while(top.size()>k) top.pop();
    size_t s=top.size(); result.resize(s);
    while(!top.empty()){result[--s]={top.top().first,idx.getExternalLabel(top.top().second)};top.pop();}
    idx.visited_list_pool_->releaseVisitedList(vl);
    return result;
}

