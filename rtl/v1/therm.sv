module therm #(
    parameter int N = 3,
    parameter logic [8*N-1:0] TH = {8'd192, 8'd128, 8'd64}
)(
    input  logic [7:0]   pixel,
    input  logic         in_valid,
    output logic [N-1:0] t,
    output logic         out_valid
);
    assign out_valid = in_valid;

    for (genvar i = 0; i < N; i++) begin : gen_th
        assign t[i] = (pixel >= TH[8*i +: 8]);
    end

endmodule
