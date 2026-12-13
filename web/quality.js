(() => {
  const names = {eth3d:"ETH3D",scannetppv2:"ScanNet++ v2",tav2_wb:"TartanAir v2 WB",all:"Mean"};
  const view = document.querySelector("#quality-views");
  const format = v => v.toFixed(2);
  const metric = (r,i,label) => {
    const d=r.delta[i], unit=i?"%":"";
    const direction=d===0?"":((d>0)===(i===0)?"better":"worse");
    const change=(d<0?"−":d>0?"+":"")+(Math.abs(d)>0 && Math.abs(d)<.0005?Math.abs(d).toPrecision(1):Math.abs(d).toFixed(3));
    return '<td data-label="'+label+'"><span>'+format(r.loopmap[i])+unit+
      ' → <b>'+format(r.ours[i])+unit+'</b></span><em class="'+direction+'">'+change+'</em></td>';
  };
  function draw() {
    const group=MEASURED.full[view.value];
    const totals=group.all;
    document.querySelector("#quality-rows").innerHTML=Object.entries(names).map(([k,name])=>{
      const row=group[k];
      return '<tr><th scope="row">'+name+'</th>'+metric(row,0,'Camera AUC@5 ↑')+
        metric(row,1,'Depth error ↓')+metric(row,2,'3D point error ↓')+
        '<td data-label="Warm speedup"><b>'+format(row.speedup)+'×</b></td></tr>';
    }).join("");
    document.querySelector("#quality-size").textContent=
      "Quality uses all "+totals.count.toLocaleString("en-US")+" matched sets. The mean gives each dataset and input size equal weight. Speedup compares total GPU times on "+
      totals.timed.toLocaleString("en-US")+" sets after warmup.";
  }
  view.addEventListener("change",draw);
  draw();
})();
