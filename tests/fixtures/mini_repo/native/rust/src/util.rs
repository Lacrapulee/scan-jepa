pub fn log(msg: &str) {
    println!("{}", msg);
}

pub fn checksum(data: &[u8]) -> usize {
    data.iter().map(|b| *b as usize).sum()
}

pub fn shadow() {
    unknown_fn(); // introuvable : non résolu
}
