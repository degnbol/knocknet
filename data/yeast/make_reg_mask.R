
setwd("/Users/christian/Google Drev/PK_TF_X/knocknet/data/yeast")

sys_pop = read.table("systematic_to_popular_names.txt", header=T, stringsAsFactors=F)
tf_edges = read.table("tf_on_gene_mask_edges.txt", header=T, stringsAsFactors=F)
pk_edges = read.table("pk_on_tf_mask_edges.txt", header=T, stringsAsFactors=F)
n_tf_pk = t(read.table("n_tf_pk.txt"))
mask = read.csv("gene.csv", header=T, row.names=1)
mask[] = 1  # by default all edges are masked without change

convert_complexes = function(pk_edges) {
    pk_source = pk_edges$PK
    pk_target = pk_edges$TF
    for (i in grep(":", pk_edges$PK)) {
        pks = strsplit(pk_edges$PK[i], ":")[[1]]
        tf = pk_edges$TF[i]
        for (pk in pks) {
            pk_source = c(pk_source, pk)
            pk_target = c(pk_target, tf)
            for (pk_other in pks) {
                if (pk != pk_other) {
                    pk_source = c(pk_source, pk)
                    pk_target = c(pk_target, pk_other)
                }
            }
        }
    }
    has_complex = grepl(":", pk_source)
    pk_source = pk_source[!has_complex]
    pk_target = pk_target[!has_complex]
    
    data.frame("source"=pk_source, "target"=pk_target)
}

pk_edges = convert_complexes(pk_edges)

pop2sys = function(pop) {
    # convert a popular name string to a systematic name string if found
    index = which(sys_pop$popular == pop)
    if (length(index) == 0) return(pop)
    sys_pop$systematic[index[1]]
}

tf_edges = apply(tf_edges, c(1, 2), pop2sys)
pk_edges = apply(pk_edges, c(1, 2), pop2sys)

colnames(tf_edges) = c("source", "target")
edges = rbind(tf_edges, pk_edges)

target_names = rownames(mask)
target_names = sub('\\.$', '', target_names)

# insert 0s for each edge as to say that we remove the reg on that edge
for (i in 1:nrow(edges)) {
    mask[target_names == edges[i, 2], colnames(mask) == edges[i, 1]] = 0
}

# we can trust PK edges less than TF edges so we set them to 0.5 instead of 0
mask[,n_tf_pk[1]:ncol(mask)][mask[,n_tf_pk[1]:ncol(mask)] == 0] = 0.5


write.csv(mask, "reg_mask.csv")


