function varargout = kvlGetImageFromOptimizer( varargin )
%
%

numberOfOutputs = 1;
if nargout > numberOfOutputs
  error( 'Too many outputs requested' )
end

output = cell( 1, numberOfOutputs );
[ output{:} ] = kvlGEMSMatlab( 'GetImageFromOptimizer', varargin{:} );

for i = 1 : nargout
  varargout{ i } = output{ i };
end
