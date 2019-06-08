
## make reg_mask and mask where reg_mask is regularization on PK edges and mask is deciding which TF edges exists

# setup
setwd("/Users/christian/Google Drev/PK_TF_X/knocknet/data/yeast")

# read ####

sys_pop = read.table("systematic_to_popular_names.txt", header=T, stringsAsFactors=F)
tf_edges = read.table("tf_edges.txt", header=T, stringsAsFactors=F)
pk_edges_EMAP = read.table("pk_edges_EMAP.txt", header=T, stringsAsFactors=F)
pk_edges_noscore = read.table("pk_edges.txt", header=T, stringsAsFactors=F)
pk_edges_noscore$Score = NaN
# notice that we might have duplicate entries if an entry is found in both EMAP and noscore.
# this just means that when setting regularization strength later, we use any value found for a unique entry
pk_edges = rbind(pk_edges_EMAP, pk_edges_noscore)
n_tf_pk = as.vector(t(read.table("n_tf_pk.txt")))
# use gene file as starting point for mask just to get the row and column values.
# by default all edges are masked without change.
mask = read.csv("gene.csv", header=T, row.names=1); mask[] = 1
mask = mask[, 1:sum(n_tf_pk)]  # we only look at direct effect from a single node to a single node
# some names end in ".1". This is added by R to get unique names. 
# The reason for duplicate names is a few proteins are both PK and TF. The PK version comes last so has .1 appended.
source_names = sub('\\.1$', '_pk', colnames(mask))
target_names = sub('\\.1$', '', rownames(mask))
# make sure PK edge source names match the _pk name version
dupl.names = sub('_pk', '', source_names[grep('_pk$', source_names)])
pk_edges$PK[pk_edges$PK %in% dupl.names] = paste0(pk_edges$PK[pk_edges$PK %in% dupl.names], '_pk')

# only useful on wilcox PK edges ####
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
# pk_edges = convert_complexes(pk_edges)
#####


pop2sys = function(pop) {
    # convert a popular name string to a systematic name string if found
    index = which(toupper(sys_pop$popular) == toupper(pop))
    if (length(index) == 0) return(pop)
    sys_pop$systematic[index[1]]
}
# make sure all popular names are converted. only PK has pop names.
# not needed anymore, converted in file.
# pk_edges$PK[pk_edges$PK == "PKP1"] = sys_pop$systematic[sys_pop$popular == "PKP1"]
# make sure all -A, -B and so on are simplified
tf_edges$gene = sub("-.*", "", tf_edges$gene)


# cite "Description of S-Score: Expression Analysis of Affymetrix GeneChips from Probe-Level Data" in mendeley
pk_edges$pval = 1 - pnorm(abs(pk_edges$Score))
# create table with each entry being an edge with its regularization strength
edges = rbind(data.frame(source=tf_edges$TF, target=tf_edges$gene, reg=tf_edges$pval),
              data.frame(source=pk_edges$PK, target=pk_edges$Substrate, reg=pk_edges$pval))
# by default we set reg strength to 0.5 since an edge in this list with NaN is expected to exist,
# but is still less trustworthy than edges found in EMAP
edges$reg[is.nan(edges$reg)] = 0.5

# insert reg strength for each entry in "edges".
# if there are multiple entries for the same unique edge, we use the most optimistic reg strength value,
# which means the 1 used at the start is replaced with new values as it is supposed to and it means if an
# edge is found in both EMAP and noscore, the one from EMAP is used.
notfound = rep(F, nrow(edges))
for (i in 1:nrow(edges)) {
    row.idx = target_names == edges$target[i]
    col.idx = source_names == edges$source[i]
    if (length(mask[row.idx, col.idx]) == 0) { notfound[i] = T }
    else { mask[row.idx, col.idx] = min(min(edges$reg[i]), mask[row.idx, col.idx]) }
}

# here we have all true edges that could not be used in the mask
edges_notfound = edges[notfound,]
cat("Total known edges:", nrow(edges), "\n")
cat("Known edges not used in mask:", sum(notfound), "\n")

reg_mask = function(mask) {
    # create a PK reg_mask from a TFPK reg mask
    reg_mask = mask
    reg_mask[,1:n_tf_pk[1]] = 1
    reg_mask
}

edge_mask = function(mask) {
    # create a TF edge mask from a TFPK reg mask
    edge_mask = mask
    edge_mask[,(n_tf_pk[1] + 1):ncol(edge_mask)] = 0
    edge_mask = edge_mask != 1
    # mul with 1 to convert bool to int
    edge_mask * 1
}

write.csv(reg_mask(mask), "reg_mask.csv")
write.csv(edge_mask(mask), "mask.csv")

# cross-validation ####
# create 10 reg_masks for cross-validation where 10 percent of trusted edges are unknown in each

# now forget about edges not used and only use PK edges
index = !notfound; index[1:nrow(tf_edges)] = FALSE
edges_for_cv = edges[index,]
# the 10 percent we remove has to come from the most trustworthy, so p-value < 5
set.seed(2481)
remove.idx = sample(which(edges_for_cv$reg < 0.5))
n = length(remove.idx)

for (cv in 1:10) {
    # the indexes to remove in this cross-validation
    cv_remove.idx = remove.idx[1+((cv-1)*n/10):(cv*n/10)]
    # keep all edges as known edges except for the indexes specified in cv_remove.idx
    cv_edges = edges_for_cv[-cv_remove.idx,]
    # copy the mask and reset PK
    cv_mask = mask; cv_mask[,(n_tf_pk[1] + 1):ncol(cv_mask)] = 1
    
    # add all the PK reg values into the cv_mask one edge at a time from the reduced cv set
    for (i in 1:nrow(cv_edges)) {
        row.idx = target_names == cv_edges$target[i]
        col.idx = source_names == cv_edges$source[i]
        if (length(cv_mask[row.idx, col.idx]) > 0) {
            cv_mask[row.idx, col.idx] = min(min(cv_edges$reg[i]), cv_mask[row.idx, col.idx])
        }
    }
    
    write.csv(reg_mask(cv_mask), paste0("reg_mask_cv", cv-1, ".csv"))
}



